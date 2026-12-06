"""Mapping check on continuous RBL play: how often a frame gets a trusted lane, and how accurate the
lane homography is away from the lane.

    python scripts/rbl_mapping_check.py [--workers 10]

For each in-sample game, one frame every STEP_S seconds over a stretch of live play (WINDOWS) is run
through the white-line lane detector. Per frame: status of the top lane and the time to detect.

Accuracy away from the lane needs no clicks. The homography comes from the 4 lane corners only, so court
lines the fit never sees are a check on it. Each FIBA line is projected through the homography and,
at every projected point in the frame (outside graphics), the distance to the nearest white-line pixel
is measured, in pixels and in court metres (pixel distance / local scale across the line). Lines:

- independent (not used by the detector at all): near and far sidelines, centre line, centre circle,
  the far-end lane and free-throw line;
- selection-only (used to pick the quad, not to fit it): baseline outside the lane, 3-point line,
  free-throw semicircle.

A line is "visible" in a frame if at least MIN_POINTS of its projected points lie in the frame. Its error
is the median distance over those points, capped at CAP_PX (players hide parts of lines; the median
ignores short gaps). "Near" sideline = the one lower in the image.

Frames and debug images go to courtvision_data/rbl/mapping/ (not committed); tables to
results/rbl/mapping/.
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from courtvision import fiba_court as fc  # noqa: E402
from courtvision.line_lane_detect import LineLaneParams, detect_lanes, white_line_mask  # noqa: E402
from courtvision.overlays import overlay_mask_for_video  # noqa: E402
from courtvision.rbl.venues import RBL_DATA, VENUES  # noqa: E402
from courtvision.rbl.video import extract_frames, frame_index_of  # noqa: E402

OUT = ROOT / "results" / "rbl" / "mapping"
WORK = RBL_DATA / "mapping"
WINDOWS = {"bk_arena": (20 * 60, 30 * 60), "petit_stade": (20 * 60, 30 * 60)}  # seconds; 1st-quarter play
STEP_S = 2.0
MIN_POINTS = 20
CAP_PX = 50.0
STEP_M = 0.1
COLOURS = {"detected": (0, 255, 0), "partial": (0, 200, 255), "none": (0, 0, 255)}


def check_lines(step=STEP_M) -> dict:
    """{name: (points (N, 2), group)} in the detector's court frame (metres, baseline inner edge x=0)."""
    h = fc.LINE_W / 2
    sy = fc.HALF_W + h          # sideline centrelines
    full = 2 * fc.HALF_LEN
    far_bl = full - fc.BASELINE_X
    far_ft = full - fc.FT_X
    seg, arc = fc._segment, fc._arc
    m = fc.model_lines(step)
    base = m["baseline"]
    out = {
        "sideline_a": (seg((fc.BASELINE_X, -sy), (far_bl, -sy), step), "independent"),
        "sideline_b": (seg((fc.BASELINE_X, sy), (far_bl, sy), step), "independent"),
        "centre_line": (seg((fc.HALF_LEN, -fc.HALF_W), (fc.HALF_LEN, fc.HALF_W), step), "independent"),
        "centre_circle": (arc((fc.HALF_LEN, 0), fc.FT_RADIUS - h, 0, 2 * np.pi, step), "independent"),
        "far_lane": (np.vstack([seg((far_ft, -fc.LANE_Y), (far_bl, -fc.LANE_Y), step),
                                seg((far_ft, fc.LANE_Y), (far_bl, fc.LANE_Y), step)]), "independent"),
        "far_free_throw": (seg((far_ft, -fc.LANE_Y), (far_ft, fc.LANE_Y), step), "independent"),
        "baseline_outside_lane": (base[np.abs(base[:, 1]) > fc.LANE_HALF_W], "selection"),
        "three_point": (m["three_point"], "selection"),
        "ft_circle": (m["ft_circle"], "selection"),
    }
    return out


def _normals(q):
    t = np.gradient(q, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    return np.column_stack([-t[:, 1], t[:, 0]])


def _project(H, pts):
    p = np.column_stack([pts, np.ones(len(pts))]) @ H.T
    front = p[:, 2] > 1e-9
    xy = np.full((len(pts), 2), np.nan)
    xy[front] = p[front, :2] / p[front, 2:]
    return xy


def line_errors(H, mask, exclude, lines):
    """{name: dict(n, median_px, median_m, frac_3px)} for lines with >= MIN_POINTS points in the frame."""
    hgt, wid = mask.shape
    dist = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5)
    res = {}
    for name, (pts, group) in lines.items():
        nrm = _normals(pts)
        xy = _project(H, pts)
        a, b = _project(H, pts + 0.05 * nrm), _project(H, pts - 0.05 * nrm)
        scale = np.linalg.norm(a - b, axis=1) / 0.1           # px per metre across the line
        ok = np.isfinite(xy).all(1) & np.isfinite(scale) & (scale > 0)
        xi = np.round(np.nan_to_num(xy[:, 0], nan=-1)).astype(int)
        yi = np.round(np.nan_to_num(xy[:, 1], nan=-1)).astype(int)
        ok &= (xi >= 0) & (xi < wid) & (yi >= 0) & (yi < hgt)
        if exclude is not None:
            ok[ok] &= exclude[yi[ok], xi[ok]] == 0
        if ok.sum() < MIN_POINTS:
            continue
        d = np.minimum(dist[yi[ok], xi[ok]], CAP_PX)
        res[name] = {"group": group, "n": int(ok.sum()), "median_px": round(float(np.median(d)), 2),
                     "median_m": round(float(np.median(d / scale[ok])), 3),
                     "frac_3px": round(float((d <= 3).mean()), 3),
                     "mean_y_img": float(xy[ok, 1].mean())}
    # name the sidelines by image position
    sides = [k for k in ("sideline_a", "sideline_b") if k in res]
    if len(sides) == 2:
        near = max(sides, key=lambda k: res[k]["mean_y_img"])
        far = min(sides, key=lambda k: res[k]["mean_y_img"])
        res["near_sideline"], res["far_sideline"] = res.pop(near), res.pop(far)
    elif len(sides) == 1:
        res["one_sideline"] = res.pop(sides[0])
    return res


def draw_model(img, H, lines, colour=(255, 0, 255)):
    for pts, _ in lines.values():
        xy = _project(H, pts)
        good = np.isfinite(xy).all(1) & (np.abs(xy) < 1e5).all(1)
        for p, q, g1, g2 in zip(xy[:-1], xy[1:], good[:-1], good[1:]):
            if g1 and g2 and np.linalg.norm(q - p) < 50:
                cv2.line(img, tuple(np.round(p).astype(int)), tuple(np.round(q).astype(int)), colour, 1,
                         cv2.LINE_AA)


def lane_homography(corners):
    """Court (painted-lane corners) -> image."""
    return cv2.getPerspectiveTransform(fc.PAINTED_LANE_CORNERS.astype(np.float32), corners.astype(np.float32))


_EXCLUDE = {}


def _work(args):
    key, path = args
    exclude = _EXCLUDE[key]
    frame = cv2.imread(str(path))
    t = time.time()
    lanes = detect_lanes(frame, exclude)
    dt = time.time() - t
    top = lanes[0] if lanes else None
    rec = {"game": key, "frame": frame_index_of(path), "detect_s": round(dt, 2), "n_lanes": len(lanes),
           "status": top.status if top else "none",
           "failures": ";".join(top.failures) if top else "",
           "score_m": top.metrics["score_m"] if top else None,
           "corners": json.dumps(np.round(top.corners, 1).tolist()) if top else ""}
    errs = {}
    if top is not None and top.status == "detected":
        H = lane_homography(top.corners)
        mask = white_line_mask(frame, exclude)
        errs = line_errors(H, mask, exclude, check_lines())
    rec["line_errors"] = json.dumps(errs)
    return rec


def _init(excl):
    _EXCLUDE.update(excl)


def frames_for(venue):
    cap = cv2.VideoCapture(str(venue.video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    s0, s1 = WINDOWS[venue.name]
    idx = (np.arange(s0, s1, STEP_S) * fps).astype(int)
    d = WORK / "frames" / venue.name
    have = {frame_index_of(p): p for p in d.glob("f_*.png")}
    missing = [i for i in idx if i not in have]
    if missing:
        for p in extract_frames(venue.video_path, missing, d):
            have[frame_index_of(p)] = p
    return [have[i] for i in idx if i in have], fps


def summarise(df, fps):
    lines = []
    for key, g in df.groupby("game"):
        n = len(g)
        st = g.status.value_counts()
        lines.append(f"\n== {key}: {n} frames, every {STEP_S:g} s ==")
        lines.append(f"top lane: detected {st.get('detected', 0)} ({st.get('detected', 0) / n:.0%}), "
                     f"partial {st.get('partial', 0)}, none {st.get('none', 0)}")
        lines.append(f"detect time: median {g.detect_s.median():.1f} s, p90 {g.detect_s.quantile(0.9):.1f} s, "
                     f"max {g.detect_s.max():.1f} s")
        # gaps between trusted frames, in seconds of video
        t = np.sort(g.loc[g.status == "detected", "frame"].to_numpy()) / fps
        if len(t) > 1:
            gaps = np.diff(t) - STEP_S
            gaps = gaps[gaps > 0]
            if len(gaps):
                lines.append(f"gaps without a trusted lane: {len(gaps)}, median {np.median(gaps):.0f} s, "
                             f"longest {gaps.max():.0f} s")
        rows = []
        for _, r in g[g.status == "detected"].iterrows():
            for name, e in json.loads(r.line_errors).items():
                rows.append({"line": name, **e})
        if rows:
            e = pd.DataFrame(rows)
            agg = e.groupby("line").agg(group=("group", "first"), frames=("n", "size"),
                                        median_px=("median_px", "median"), p90_px=("median_px", lambda s: s.quantile(0.9)),
                                        median_m=("median_m", "median"), p90_m=("median_m", lambda s: s.quantile(0.9)),
                                        within_5px=("median_px", lambda s: (s <= 5).mean()))
            lines.append(agg.sort_values(["group", "line"]).round(3).to_string())
    return "\n".join(lines)


def debug_images(df, frames_by, every=8):
    lines = check_lines()
    for key, g in df.groupby("game"):
        d = WORK / "debug" / key
        d.mkdir(parents=True, exist_ok=True)
        thumbs = []
        for _, r in g.iterrows():
            img = cv2.imread(str(frames_by[(key, r.frame)]))
            if r.status == "detected":
                H = lane_homography(np.array(json.loads(r.corners)))
                draw_model(img, H, lines)
            if r.corners:
                c = np.array(json.loads(r.corners)).round().astype(np.int32)
                cv2.polylines(img, [c], True, COLOURS[r.status], 2)
            cv2.putText(img, f"{r.frame} {r.status}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, COLOURS[r.status], 2)
            if r.status == "detected" and len(thumbs) % every == 0:
                cv2.imwrite(str(d / f"{r.frame:06d}.jpg"), img)
            th = cv2.resize(img, (320, 180))
            cv2.rectangle(th, (0, 0), (319, 179), COLOURS[r.status], 4)
            thumbs.append(th)
        per, cols = 60, 6
        for s in range(0, len(thumbs), per):
            t = thumbs[s:s + per]
            t += [np.zeros_like(t[0])] * (-len(t) % cols)
            sheet = np.vstack([np.hstack(t[i:i + cols]) for i in range(0, len(t), cols)])
            cv2.imwrite(str(d / f"sheet_{s // per:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--summary-only", action="store_true", help="re-summarise the saved CSV")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    csv = OUT / "mapping_frames.csv"
    venues = [v for v in VENUES.values() if v.name in WINDOWS] if isinstance(VENUES, dict) else \
        [v for v in VENUES if v.name in WINDOWS]
    frames_by, fps_by, jobs, excl = {}, {}, [], {}
    for v in venues:
        paths, fps = frames_for(v)
        fps_by[v.name] = fps
        for p in paths:
            frames_by[(v.name, frame_index_of(p))] = p
            jobs.append((v.name, p))
        if not args.summary_only:
            excl[v.name] = overlay_mask_for_video(v.video_path)
    if not args.summary_only:
        with Pool(args.workers, initializer=_init, initargs=(excl,)) as pool:
            recs = []
            for i, r in enumerate(pool.imap_unordered(_work, jobs, chunksize=1)):
                recs.append(r)
                if (i + 1) % 25 == 0:
                    print(f"{i + 1}/{len(jobs)}", flush=True)
        df = pd.DataFrame(recs).sort_values(["game", "frame"])
        df.to_csv(csv, index=False)
    df = pd.read_csv(csv, keep_default_na=False, na_values=[""])
    df["corners"] = df["corners"].fillna("")
    fps = next(iter(fps_by.values()))
    text = summarise(df, fps)
    (OUT / "mapping_summary.txt").write_text(text + "\n")
    print(text)
    debug_images(df, frames_by)


if __name__ == "__main__":
    main()
