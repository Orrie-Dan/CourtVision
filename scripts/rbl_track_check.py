"""Court tracking check on continuous RBL play (courtvision/court_tracker.py).

    python scripts/rbl_track_check.py [--workers 10] [--games bk_arena,petit_stade] [--summary-only]

Runs the tracker at FPS frames per second over the same windows as scripts/rbl_mapping_check.py, split
into CHUNK_S-second chunks that each start cold (no state from the previous chunk), and compares with
that check's per-frame lane detections (results/rbl/mapping/mapping_frames.csv, one frame every 2 s):

- coverage: frames with an accepted homography, vs frames with a trusted lane;
- agreement: on frames where the tracker carried the court from a neighbouring frame ("tracked" forwards
  or "tracked_back" by the backward fill, so the lane detection of that frame was not used) and the lane
  detector found a trusted lane, the distance between the tracker's projected lane corners and the
  detected corners;
- the four false trusted lanes found in the mapping check.

Frames are decoded straight from the videos; contact sheets go to courtvision_data/rbl/tracking/
(not committed), tables to results/rbl/tracking/.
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
from courtvision.court_tracker import TRACK_STATUSES, CourtTracker  # noqa: E402
from courtvision.overlays import overlay_mask_for_video  # noqa: E402
from courtvision.rbl.venues import RBL_DATA, VENUES  # noqa: E402

OUT = ROOT / "results" / "rbl" / "tracking"
WORK = RBL_DATA / "tracking"
MAPPING = ROOT / "results" / "rbl" / "mapping" / "mapping_frames.csv"
WINDOWS = {"bk_arena": (20 * 60, 30 * 60), "petit_stade": (20 * 60, 30 * 60)}  # same as rbl_mapping_check
FALSE_LANES = {("petit_stade", 45660), ("bk_arena", 52680), ("bk_arena", 47280), ("bk_arena", 46080)}
FPS = 5
CHUNK_S = 60
FAR_LANE = np.column_stack([fc.COURT_LEN - fc.PAINTED_LANE_CORNERS[:, 0], fc.PAINTED_LANE_CORNERS[:, 1]])

_EXCLUDE = {}


def _init(excl):
    _EXCLUDE.update(excl)


def _project(H, pts):
    p = np.column_stack([pts, np.ones(len(pts))]) @ np.asarray(H).T
    return p[:, :2] / p[:, 2:]


def _chunk(job):
    game, video, f0, f1, step = job
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    tr = CourtTracker(_EXCLUDE[game])
    rows = []
    f = f0
    while f < f1:
        ok, frame = cap.read()
        if not ok:   # a short chunk would silently drop frames (seen once under memory pressure)
            raise RuntimeError(f"{game}: could not read frame {f} of chunk {f0}-{f1}")
        if (f - f0) % step == 0:
            t = time.perf_counter()
            out = tr.update(frame)
            assert out["index"] == len(rows)
            rows.append({"game": game, "frame": f, "chunk_start": f0, "status": out["status"],
                         "reason": out["reason"], "motion": out.get("motion", ""),
                         "secs": round(time.perf_counter() - t, 3), "metrics": json.dumps(out["metrics"]),
                         "fail_metrics": json.dumps(out.get("fail_metrics", {})),
                         "H": json.dumps(np.round(out["H"], 8).tolist()) if out["H"] is not None else ""})
            for j, r in out["backfill"]:   # the backward fill's time is counted in this frame's secs
                rows[j].update(status=r["status"], motion=r["motion"], metrics=json.dumps(r["metrics"]),
                               reason=rows[j]["reason"] + " back:ok",
                               H=json.dumps(np.round(r["H"], 8).tolist()))
        f += 1
    cap.release()
    return rows


def lane_corner_error(H, corners):
    """Max corner distance between the detected lane and the nearer of the tracker's two lanes."""
    c = np.asarray(corners)
    errs = []
    for lane in (fc.PAINTED_LANE_CORNERS, FAR_LANE):
        p = _project(H, lane)
        # corner naming (upper/lower) may differ: match corners as sets
        d = np.linalg.norm(p[:, None] - c[None], axis=2)
        errs.append(d.min(axis=0).max())
    return float(min(errs))


def summarise(df, mp):
    lines = []
    for game, g in df.groupby("game"):
        n = len(g)
        st = g.status.value_counts()
        lines.append(f"\n== {game}: {n} frames at {FPS} fps ==")
        lines.append("status: " + ", ".join(f"{k} {st.get(k, 0)} ({st.get(k, 0) / n:.0%})" for k in TRACK_STATUSES))
        lines.append(f"with homography: {(g.status != 'none').sum()} ({(g.status != 'none').mean():.0%})")
        lines.append(f"time per frame: median {g.secs.median():.2f} s, p90 {g.secs.quantile(.9):.2f} s, "
                     f"mean {g.secs.mean():.2f} s (detection runs: {(g.reason.str.contains('detect:')).sum()})")
        m = mp[mp.game == game].merge(g, on=["game", "frame"], how="inner", suffixes=("_lane", "_trk"))
        lane_ok = (m.status_lane == "detected") & ~m.apply(lambda r: (r.game, r.frame) in FALSE_LANES, axis=1)
        has_h = m.status_trk != "none"
        lines.append(f"on the {len(m)} mapping-check frames: trusted correct lane {lane_ok.sum()}, "
                     f"tracker homography {has_h.sum()}; both {(lane_ok & has_h).sum()}, "
                     f"lane only {(lane_ok & ~has_h).sum()}, tracker only {(~lane_ok & has_h).sum()}")
        for status in ("tracked", "tracked_back"):
            a = m[lane_ok & (m.status_trk == status)]
            if not len(a):
                continue
            e = np.array([lane_corner_error(json.loads(r.H), json.loads(r.corners)) for _, r in a.iterrows()])
            lines.append(f"agreement with independent lane detections ({len(a)} {status} frames): max-corner "
                         f"median {np.median(e):.1f} px, p90 {np.quantile(e, .9):.1f} px, max {e.max():.1f} px, "
                         f"<= 10 px {(e <= 10).mean():.0%}")
            worst = a.assign(err=e).sort_values("err", ascending=False).head(5)
            lines.append("  worst: " + ", ".join(f"{r.frame} ({r.err:.0f} px)" for _, r in worst.iterrows()))
        for gm, fr in sorted(FALSE_LANES):
            if gm == game:
                r = g[g.frame == fr]
                if len(r):
                    lines.append(f"false lane frame {fr}: tracker {r.status.iloc[0]} ({r.reason.iloc[0][:80]})")
    return "\n".join(lines)


def sheets(df, videos, every=5, per=60, cols=6):
    lines = fc.full_court_lines(0.25)
    colours = {"detected": (255, 255, 0), "tracked": (0, 255, 0), "tracked_back": (0, 200, 255), "none": (0, 0, 255)}
    for game, g in df.groupby("game"):
        d = WORK / game
        d.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(videos[game]))
        thumbs = []
        for _, r in g.iloc[::every].iterrows():
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(r.frame))
            ok, img = cap.read()
            if not ok:
                continue
            if r.H:
                H = np.array(json.loads(r.H))
                for pts in lines.values():
                    p = _project(H, pts)
                    good = np.isfinite(p).all(1) & (np.abs(p) < 1e4).all(1)
                    for a, b, ga, gb in zip(p[:-1], p[1:], good[:-1], good[1:]):
                        if ga and gb:
                            cv2.line(img, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), (255, 0, 255), 2)
            cv2.putText(img, f"{r.frame} {r.status}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.3, colours[r.status], 3)
            th = cv2.resize(img, (320, 180))
            cv2.rectangle(th, (0, 0), (319, 179), colours[r.status], 4)
            thumbs.append(th)
        cap.release()
        for s in range(0, len(thumbs), per):
            t = thumbs[s:s + per]
            t += [np.zeros_like(t[0])] * (-len(t) % cols)
            sheet = np.vstack([np.hstack(t[i:i + cols]) for i in range(0, len(t), cols)])
            cv2.imwrite(str(d / f"sheet_{s // per:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--games", default=",".join(WINDOWS))
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    csv = OUT / "tracking_frames.csv"
    games = args.games.split(",")
    videos = {k: VENUES[k].video_path for k in games}
    if not args.summary_only:
        jobs, excl = [], {}
        for k in games:
            cap = cv2.VideoCapture(str(videos[k]))
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            step = int(round(fps / FPS))
            s0, s1 = WINDOWS[k]
            for c in range(s0, s1, CHUNK_S):
                jobs.append((k, videos[k], int(c * fps), int(min(c + CHUNK_S, s1) * fps), step))
            excl[k] = overlay_mask_for_video(videos[k])
        # Each finished chunk is saved at once and skipped on a rerun, so an interrupted run keeps its work.
        chunk_dir = WORK / "chunks"
        chunk_dir.mkdir(parents=True, exist_ok=True)

        def chunk_file(job):
            return chunk_dir / f"{job[0]}_{job[2]}_{job[3]}_{job[4]}.csv"

        todo = [j for j in jobs if not chunk_file(j).exists()]
        print(f"{len(jobs) - len(todo)} of {len(jobs)} chunks already done", flush=True)
        t = time.perf_counter()
        if todo:
            with Pool(min(args.workers, len(todo)), initializer=_init, initargs=(excl,)) as pool:
                for i, r in enumerate(pool.imap_unordered(_chunk, todo)):
                    if r:
                        j = next(j for j in todo if j[0] == r[0]["game"] and j[2] == r[0]["chunk_start"])
                        pd.DataFrame(r).to_csv(chunk_file(j), index=False)
                    print(f"chunk {i + 1}/{len(todo)} done ({time.perf_counter() - t:.0f} s)", flush=True)
        df = pd.concat([pd.read_csv(chunk_file(j), keep_default_na=False) for j in jobs if chunk_file(j).exists()])
        df.sort_values(["game", "frame"]).to_csv(csv, index=False)
    df = pd.read_csv(csv, keep_default_na=False)
    df["secs"] = df.secs.astype(float)
    mp = pd.read_csv(MAPPING, keep_default_na=False)
    text = summarise(df, mp)
    (OUT / "tracking_summary.txt").write_text(text + "\n")
    print(text)
    sheets(df, videos)


if __name__ == "__main__":
    main()
