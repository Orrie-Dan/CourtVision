"""Held-out check of the white-line lane detector on RBL games never looked at during development.

    python scripts/rbl_heldout_eval.py                 # sample frames, pick GT frames, write the annotation page
    python scripts/rbl_heldout_eval.py --gt FILE.json  # score the detector against the clicked corners

The detector uses no per-venue settings: broadcast graphics are found from each video. Ground-truth frames
are drawn uniformly from the sampled frames before the detector runs and are then frozen
(results/rbl/heldout/gt_frames.json), so detector changes cannot move them. Videos and frames live in
courtvision_data/rbl_heldout/ (not committed).
"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from courtvision.geometry import corner_errors  # noqa: E402
from courtvision.line_lane_detect import LineLaneParams, detect_lanes  # noqa: E402
from courtvision.overlays import overlay_mask_for_video  # noqa: E402
from courtvision.rbl.annotate import load_ground_truth, write_annotation_page  # noqa: E402
from courtvision.rbl.video import extract_frames, frame_index_of, sample_frame_indices  # noqa: E402

DATA = ROOT / "courtvision_data" / "rbl_heldout"
OUT = ROOT / "results" / "rbl" / "heldout"
GAMES = {  # key -> video file. Regular-season games, July 2026, a different month from the tuning games.
    "bk_arena_20260717": "20260717_jYNyM1uYQcg.mp4",    # Patriots vs APR BBC, BK Arena
    "petit_stade_20260724": "20260724_aLmH5p3syZI.mp4",  # RSSB Tigers vs APR BBC, Petit Stade
}
N_SAMPLES = 200
GT_PER_GAME = 25


def sample(key):
    video = DATA / GAMES[key]
    d = DATA / "frames" / key
    paths = sorted(d.glob("f_*.png"))
    if len(paths) < N_SAMPLES:
        cap = cv2.VideoCapture(str(video))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        paths = extract_frames(video, sample_frame_indices(n, N_SAMPLES), d)
    return {frame_index_of(p): p for p in paths}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", type=Path, help="ground-truth JSON downloaded from the annotation page")
    ap.add_argument("--smooth-grow", type=int, help="override LineLaneParams.smooth_grow_px (experiments)")
    args = ap.parse_args()
    params = LineLaneParams() if args.smooth_grow is None else replace(LineLaneParams(), smooth_grow_px=args.smooth_grow)
    out_csv = OUT / ("heldout_scores.csv" if args.smooth_grow is None else f"heldout_scores_smooth{args.smooth_grow}.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    gt_file = OUT / "gt_frames.json"
    rng = np.random.default_rng(20261125)
    samples = {k: sample(k) for k in GAMES}
    if not gt_file.exists():
        gt_frames = {k: sorted(rng.choice(sorted(v), GT_PER_GAME, replace=False).tolist()) for k, v in samples.items()}
        gt_file.write_text(json.dumps(gt_frames, indent=1))
        items = [(f"{k}/{f}", cv2.imread(str(samples[k][f]))) for k, fs in gt_frames.items() for f in fs]
        page = write_annotation_page(items, DATA / "rbl_heldout_ground_truth.html",
                                     download_name="rbl_heldout_ground_truth.json")
        print(f"annotation page -> {page}")
    gt_frames = json.loads(gt_file.read_text())
    if not args.gt:
        return

    gt = load_ground_truth(args.gt)
    assert {k for k, _ in gt} <= set(GAMES), "ground truth for unknown games"
    rows = []
    for key in GAMES:
        overlays = overlay_mask_for_video(DATA / GAMES[key])
        for f in gt_frames[key]:
            pts = gt[(key, f)]
            lanes = detect_lanes(cv2.imread(str(samples[key][f])), overlays, params)
            top = lanes[0] if lanes else None
            rec = {"game": key, "frame": f, "gt_visible": pts is not None, "n_lanes": len(lanes),
                   "status": top.status if top else "none", "score_m": top.metrics["score_m"] if top else None,
                   "all_lanes": json.dumps([{"status": d.status, "corners": np.round(d.corners, 1).tolist(),
                                             "score_m": d.metrics["score_m"]} for d in lanes])}
            if pts is not None and top is not None:
                e, mean, mx = corner_errors(top.corners, pts)  # the top lane, not the nearest: no help from GT
                rec.update(mean_err_px=round(mean, 2), max_err_px=round(mx, 2), corner_err_px=e.round(2).tolist())
                # Wide shots show both lanes and the annotator clicks one of them: also score the returned
                # lane nearest the clicked one (the stage-1 rule), so a correct far-end lane ranked first
                # is not counted as a ~1000 px error.
                i = int(np.argmin([np.linalg.norm(d.corners.mean(0) - np.mean(pts, 0)) for d in lanes]))
                _, nmean, nmx = corner_errors(lanes[i].corners, pts)
                rec.update(nearest_lane=i, nearest_status=lanes[i].status, nearest_max_err_px=round(nmx, 2))
            rows.append(rec)
    s = pd.DataFrame(rows)
    s.to_csv(out_csv, index=False)
    vis = s[s.gt_visible]
    trusted = vis[vis.status == "detected"]
    print(f"GT frames: {len(s)}, lane visible in {len(vis)}; top lane trusted ('detected') in {len(trusted)}")
    if len(trusted):
        print(f"trusted: within 10 px {(trusted.max_err_px <= 10).sum()} / {len(trusted)}, median max-corner "
              f"{trusted.max_err_px.median():.2f} px, worst {trusted.max_err_px.max():.2f} px")
    near = vis[vis.n_lanes > 0]
    if len(near):
        print(f"nearest returned lane (stage-1 rule): found in {len(near)} / {len(vis)}, within 10 px "
              f"{(near.nearest_max_err_px <= 10).sum()}, median max-corner {near.nearest_max_err_px.median():.2f} px, "
              f"worst {near.nearest_max_err_px.max():.2f} px")
    fp = s[~s.gt_visible & (s.n_lanes > 0)]
    print(f"lanes on frames annotated 'not visible': {len(fp)} ({(fp.status == 'detected').sum()} trusted)")
    print(s.drop(columns="all_lanes").to_string(index=False))


if __name__ == "__main__":
    main()
