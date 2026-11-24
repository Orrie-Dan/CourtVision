"""RBL lane detection, step 1: sample frames, detect the lane per frame, build the ground-truth page,
and score detections against ground truth once it exists.

    python scripts/rbl_lane_eval.py                 # sample + detect + sheets + annotation page
    python scripts/rbl_lane_eval.py --gt FILE.json  # also score against the annotated ground truth

Frames, contact sheets and the annotation page go to courtvision_data/rbl/ (not committed);
the detection CSV and the scored summary go to results/rbl/stage1/.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from courtvision.geometry import corner_errors  # noqa: E402
from courtvision.rbl.annotate import load_ground_truth, write_annotation_page  # noqa: E402
from courtvision.rbl.lane_detect import detect_lane  # noqa: E402
from courtvision.rbl.venues import RBL_DATA, VENUES  # noqa: E402
from courtvision.rbl.video import extract_frames, frame_index_of, sample_frame_indices  # noqa: E402
from courtvision.viz import draw_polygon  # noqa: E402

N_SAMPLES = 200
GT_PER_VENUE = 25          # uniform over the sampled frames; close-ups are marked "not visible"
OUT = ROOT / "results" / "rbl" / "stage1"
COLOURS = {"detected": (0, 255, 0), "partial": (0, 200, 255)}


def sample(venue):
    d = RBL_DATA / "frames" / venue.name
    paths = sorted(d.glob("f_*.png"))
    if len(paths) < N_SAMPLES:
        cap = cv2.VideoCapture(str(venue.video_path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        paths = extract_frames(venue.video_path, sample_frame_indices(n, N_SAMPLES), d)
    return paths


def contact_sheets(venue, rows, frames, out_dir, cols=6, per=30, tw=320):
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in range(0, len(rows), per):
        thumbs = []
        for r in rows[s:s + per]:
            img = frames[r["frame"]].copy()
            if r["corners"] is not None:
                draw_polygon(img, np.array(r["corners"]), COLOURS[r["status"]], 3)
            th = cv2.resize(img, (tw, tw * 9 // 16))
            cv2.putText(th, f"{r['frame']} {r['status'][:3]}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            thumbs.append(th)
        thumbs += [np.zeros_like(thumbs[0])] * (-len(thumbs) % cols)
        sheet = np.vstack([np.hstack(thumbs[i:i + cols]) for i in range(0, len(thumbs), cols)])
        cv2.imwrite(str(out_dir / f"{venue.name}_{s // per:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


def pick_gt(rows, rng):
    """Uniform draw from all sampled frames, independent of the detector's output."""
    return sorted(rng.choice([r["frame"] for r in rows], GT_PER_VENUE, replace=False).tolist())


def score(df, gt):
    rows = []
    for (venue, frame), pts in gt.items():
        r = df[(df.venue == venue) & (df.frame == frame)]
        assert len(r) == 1, f"{venue}/{frame} not in detections"
        r = r.iloc[0]
        rec = {"venue": venue, "frame": frame, "gt_visible": pts is not None, "status": r.status}
        if pts is not None and r.status != "none":
            e, mean, mx = corner_errors(json.loads(r.corners), pts)
            rec.update(mean_err_px=round(mean, 2), max_err_px=round(mx, 2), corner_err_px=e.round(2).tolist())
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", type=Path, help="ground-truth JSON downloaded from the annotation page")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261124)
    all_rows, gt_items = [], []
    gt_file = OUT / "gt_frames.json"
    gt_frames = json.loads(gt_file.read_text()) if gt_file.exists() else {}
    for venue in VENUES.values():
        paths = sample(venue)
        frames, rows = {}, []
        for p in paths:
            idx = frame_index_of(p)
            frames[idx] = cv2.imread(str(p))
            d = detect_lane(frames[idx], venue)
            rows.append({"venue": venue.name, "frame": idx, "time_s": round(idx / 30.0, 1), "status": d.status,
                         "failures": ";".join(d.failures),
                         "corners": None if d.corners is None else np.round(d.corners, 1).tolist(),
                         "metrics": d.metrics})
        contact_sheets(venue, rows, frames, RBL_DATA / "eval")
        if venue.name not in gt_frames:  # picked once, then frozen so detector changes cannot move them
            gt_frames[venue.name] = pick_gt(rows, rng)
        gt_items += [(f"{venue.name}/{f}", frames[f]) for f in gt_frames[venue.name]]
        all_rows += rows
        counts = pd.Series([r["status"] for r in rows]).value_counts().to_dict()
        print(f"{venue.name}: {len(rows)} frames, {counts}")

    df = pd.DataFrame(all_rows)
    df["corners"] = df.corners.map(lambda c: None if c is None else json.dumps(c))
    df["metrics"] = df.metrics.map(json.dumps)
    df.to_csv(OUT / "lane_detections.csv", index=False)
    gt_file.write_text(json.dumps(gt_frames, indent=1))
    page = write_annotation_page(gt_items, RBL_DATA / "rbl_lane_ground_truth.html")
    print(f"detections -> {OUT / 'lane_detections.csv'}\nsheets -> {RBL_DATA / 'eval'}\nannotation page -> {page}")

    if args.gt:
        s = score(df, load_ground_truth(args.gt))
        s.to_csv(OUT / "lane_ground_truth_scores.csv", index=False)
        vis = s[s.gt_visible]
        hit = vis[vis.status != "none"]
        print(f"\nGT frames: {len(s)}, lane visible in {len(vis)}; detected (any) in {len(hit)}")
        if len(hit):
            print(f"corner error mean {hit.mean_err_px.mean():.2f} px, max-corner median {hit.max_err_px.median():.2f} px, "
                  f"worst {hit.max_err_px.max():.2f} px; within 10 px: {(hit.max_err_px <= 10).sum()} / {len(hit)}")
        fp = s[~s.gt_visible & (s.status != "none")]
        print(f"detections on frames annotated 'not visible': {len(fp)}")
        print(s.to_string(index=False))


if __name__ == "__main__":
    main()
