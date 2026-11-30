"""Court tracking for broadcast video: a court -> image homography for every processed frame.

The lane detector (`line_lane_detect`) calibrates a frame from its painted lane, so it fails whenever the
lane is out of view or cut by the frame edge (mid-court transition play: about a quarter of main-camera
frames, docs/rbl_mapping_check.md). Within one camera shot the court moves smoothly, so:

1. Prior: the previous frame's homography moved by the camera motion between the two frames (ORB +
   RANSAC on floor pixels only, broadcast graphics excluded: full-frame features lock onto the static
   score bug, Phase 3 finding).
2. Refinement against the WHOLE FIBA court (`fiba_court.full_court_lines`: both halves, sidelines, centre
   line, centre circle): every projected model point searches along its line normal for the nearest white
   line pixel, and Gauss-Newton (Huber-weighted, point-to-line) updates the homography, with the search
   window shrinking each round. Every frame is fitted to the painted court, so errors do not accumulate
   from frame to frame as in Phase 3's chained propagation.
3. Acceptance: enough model line on white pixels, lines in two directions, small residual, camera above
   the floor. Otherwise the frame has no homography.
4. (Re)initialisation from `detect_lanes` at the start, after a shot cut or a lost track. The detected
   lane's homography is refined and accepted by the same full-court test, so a lane-shaped false
   detection (backboard, centre-circle logo) must also fit the rest of the court. While lost, detection
   runs on the first frame and then every `detect_every_lost` frames (it is the expensive step).
5. Backward fill: while lost, each frame's line mask, floor mask and greyscale image are kept (compactly)
   until the next cut. When the court is found again, the tracker runs backwards from that frame through
   the kept frames with the same prior + refinement + acceptance, so a shot that starts at mid-court and
   only later shows a lane is covered from its start. Those frames are returned in `out["backfill"]`.

Convention: H maps court metres (fiba_court frame) to image pixels.
"""
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import fiba_court as fc
from .line_lane_detect import LineLaneParams, _camera_above_floor, detect_lanes, floor_mask, white_line_mask
from .motion import MotionParams, estimate_motion

TRACK_STATUSES = ("detected", "tracked", "tracked_back", "none")


@dataclass(frozen=True)
class TrackParams:
    model_step_m: float = 0.2
    search_px: tuple = (24, 12, 6, 4)   # normal search half-width per refinement round
    gn_iters: int = 2                   # Gauss-Newton steps per round
    cluster_px: int = 3                 # hits within this of the nearest hit form the line's cross-section
    huber_px: float = 1.5
    hit_px: int = 2                     # support: a model point counts if a mask pixel is this close
    # Acceptance (PROVISIONAL: set on in-sample RBL footage, see docs/rbl_court_tracking.md)
    min_points: int = 60                # model points matched in the last round (0.2 m each)
    min_on_frac: float = 0.5            # share of in-frame model points on a white pixel
    min_dir_spread: float = 0.1         # min eigenvalue of the matched points' court-normal scatter
    max_resid_px: float = 1.5           # median |residual| of matched points, last round
    min_hull_frac: float = 0.03         # matched points' image convex hull / frame area
    # Tracking
    cut_min_hist_corr: float = 0.5      # HSV histogram correlation with the previous frame below this = cut
    lost_after: int = 3                 # consecutive failures before the motion-carried prior is dropped
    detect_every_lost: int = 3          # while lost, lane detection on every n-th frame (backfill covers the rest)
    backfill_max: int = 300             # frames kept for the backward fill (~570 kB each at 720p); oldest dropped
    motion: MotionParams = field(default_factory=lambda: MotionParams(max_test_point_shift_px=400.0,
                                                                     min_inlier_ratio=0.3))


@dataclass
class Refinement:
    H: np.ndarray | None
    accepted: bool
    failures: list
    metrics: dict


def _model(step):
    lines = fc.full_court_lines(step)
    pts, tans = [], []
    for q in lines.values():
        t = np.gradient(q, axis=0)
        t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
        pts.append(q)
        tans.append(t)
    return np.vstack(pts), np.vstack(tans)


def _project(H, pts):
    p = np.column_stack([pts, np.ones(len(pts))]) @ H.T
    w = p[:, 2]
    front = w > 1e-9
    uv = np.full((len(pts), 2), np.nan)
    uv[front] = p[front, :2] / w[front, None]
    return uv


class _Refiner:
    def __init__(self, shape, params: TrackParams):
        self.p = params
        self.h, self.w = shape[:2]
        self.pts, self.tans = _model(params.model_step_m)
        s = max(self.h, self.w) / 2.0
        self.T = np.array([[1 / s, 0, -self.w / 2 / s], [0, 1 / s, -self.h / 2 / s], [0, 0, 1]])
        self.Ti = np.linalg.inv(self.T)
        self.s = s

    def _visible(self, H, valid):
        uv = _project(H, self.pts)
        a = _project(H, self.pts + 0.05 * self.tans)
        b = _project(H, self.pts - 0.05 * self.tans)
        t = a - b
        ok = np.isfinite(uv).all(1) & np.isfinite(t).all(1)
        x, y = np.nan_to_num(uv[:, 0], nan=-1), np.nan_to_num(uv[:, 1], nan=-1)
        ok &= (x >= 0) & (x <= self.w - 1) & (y >= 0) & (y <= self.h - 1)
        xi, yi = np.round(x).astype(int).clip(0, self.w - 1), np.round(y).astype(int).clip(0, self.h - 1)
        if valid is not None:
            ok &= valid[yi, xi]
        tn = np.linalg.norm(t, axis=1)
        ok &= tn > 1e-6
        n = np.zeros_like(t)
        n[ok] = np.column_stack([-t[ok, 1], t[ok, 0]]) / tn[ok, None]
        return uv, n, ok

    def _match(self, uv, n, ok, mask, r):
        """Signed offset along n to the centre of the nearest white cross-section, or NaN."""
        k = np.arange(-r, r + 1)
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            return np.full(len(uv), np.nan)
        sx = np.round(uv[idx, 0, None] + k[None] * n[idx, 0, None]).astype(int)
        sy = np.round(uv[idx, 1, None] + k[None] * n[idx, 1, None]).astype(int)
        inside = (sx >= 0) & (sx < self.w) & (sy >= 0) & (sy < self.h)
        hit = np.zeros(sx.shape, bool)
        hit[inside] = mask[sy[inside], sx[inside]] > 0
        d = np.full(len(uv), np.nan)
        has = hit.any(1)
        if not has.any():
            return d
        absk = np.where(hit, np.abs(k)[None], 10 ** 6)
        k0 = k[np.argmin(absk, axis=1)]
        near = hit & (np.abs(k[None] - k0[:, None]) <= self.p.cluster_px)
        cen = (near * k[None]).sum(1) / np.maximum(near.sum(1), 1)
        d[idx[has]] = cen[has]
        return d

    def _gn_step(self, H, uv, n, d, sel):
        """One Huber-weighted Gauss-Newton step; correction H' = Ti A(delta) T H in normalised image coords."""
        q = np.column_stack([uv[sel], np.ones(sel.sum())]) @ self.T.T
        x, y = q[:, 0], q[:, 1]
        z, o = np.zeros_like(x), np.ones_like(x)
        jx = np.column_stack([x, y, o, z, z, z, -x * x, -x * y]) * self.s
        jy = np.column_stack([z, z, z, x, y, o, -x * y, -y * y]) * self.s
        nn = n[sel]
        J = nn[:, :1] * jx + nn[:, 1:] * jy
        e = -d[sel]                          # residual: projected point minus line centre, along n
        a = np.abs(e)
        wgt = np.where(a <= self.p.huber_px, 1.0, self.p.huber_px / np.maximum(a, 1e-9))
        A = (J * wgt[:, None]).T @ J
        g = (J * wgt[:, None]).T @ e
        A += 1e-6 * np.trace(A) / 8 * np.eye(8)
        try:
            delta = -np.linalg.solve(A, g)
        except np.linalg.LinAlgError:
            return None
        D = np.array([[1 + delta[0], delta[1], delta[2]], [delta[3], 1 + delta[4], delta[5]], [delta[6], delta[7], 1]])
        Hn = self.Ti @ D @ self.T @ H
        if not np.isfinite(Hn).all() or abs(Hn[2, 2]) < 1e-12:
            return None
        return Hn / Hn[2, 2]

    def refine(self, H0, mask, valid=None) -> Refinement:
        p = self.p
        H = np.asarray(H0, np.float64)
        H = H / H[2, 2]
        sel = d = None
        for r in p.search_px:
            for _ in range(p.gn_iters):
                uv, n, ok = self._visible(H, valid)
                d = self._match(uv, n, ok, mask, r)
                sel = np.isfinite(d)
                if sel.sum() < max(p.min_points // 2, 8):
                    return Refinement(None, False, ["too_few_matches"], {"matched": int(sel.sum())})
                Hn = self._gn_step(H, uv, n, d, sel)
                if Hn is None:
                    return Refinement(None, False, ["degenerate_update"], {})
                H = Hn
        return self.evaluate(H, mask, valid)

    def evaluate(self, H, mask, valid=None) -> Refinement:
        p = self.p
        uv, n, ok = self._visible(H, valid)
        d = self._match(uv, n, ok, mask, p.search_px[-1])
        sel = np.isfinite(d)
        k = 2 * p.hit_px + 1
        hitmask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
        xi = np.round(np.nan_to_num(uv[:, 0], nan=0)).astype(int).clip(0, self.w - 1)
        yi = np.round(np.nan_to_num(uv[:, 1], nan=0)).astype(int).clip(0, self.h - 1)
        on = ok & hitmask[yi, xi]
        met = {"visible": int(ok.sum()), "matched": int(sel.sum()), "on": int(on.sum()),
               "on_frac": round(float(on.sum() / max(ok.sum(), 1)), 3)}
        fails = []
        if sel.sum() >= 3:
            met["resid_px"] = round(float(np.median(np.abs(d[sel]))), 2)
            cn = np.column_stack([-self.tans[sel, 1], self.tans[sel, 0]])
            met["dir_spread"] = round(float(np.linalg.eigvalsh(cn.T @ cn / len(cn))[0]), 3)
            hull = cv2.convexHull(uv[sel].astype(np.float32))
            met["hull_frac"] = round(float(cv2.contourArea(hull) / (self.h * self.w)), 3)
        else:
            met.update(resid_px=None, dir_spread=0.0, hull_frac=0.0)
        if met["matched"] < p.min_points:
            fails.append("few_points")
        if met["on_frac"] < p.min_on_frac:
            fails.append("low_support")
        if met["dir_spread"] < p.min_dir_spread:
            fails.append("one_direction")
        if met["resid_px"] is None or met["resid_px"] > p.max_resid_px:
            fails.append("high_residual")
        if met["hull_frac"] < p.min_hull_frac:
            fails.append("clustered")
        if not fails:
            centre = uv[sel].mean(0)[None]
            if not _camera_above_floor(H, centre, LineLaneParams()):
                fails.append("not_above_floor")
        return Refinement(H, not fails, fails, met)


def lane_homography(corners) -> np.ndarray:
    """Court -> image homography from the 4 painted-lane corners of a LaneDetection."""
    return cv2.getPerspectiveTransform(fc.PAINTED_LANE_CORNERS.astype(np.float32), np.asarray(corners, np.float32))


def _hist(frame):
    hsv = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [30, 16], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


class CourtTracker:
    """Stateful per-video tracker. Call `update(frame)` on frames in order (any fixed step).

    Returns a dict: status ("detected": (re)initialised from a lane detection; "tracked": carried from
    the previous frame and refined; "none": no accepted homography), H (court -> image, or None),
    reason (why there is no H / why detection ran), metrics of the accepted refinement, index (the
    frame's position in the sequence of update() calls, from 0), and backfill: a list of
    (index, result) for EARLIER frames that the backward fill has now given a homography (status
    "tracked_back"); callers replace their stored results for those indices.
    """

    def __init__(self, exclude=None, params: TrackParams = TrackParams(),
                 lane_params: LineLaneParams = LineLaneParams(), detect_fn=None):
        self.exclude = exclude
        self.p = params
        self.lane_params = lane_params
        self.detect_fn = detect_fn  # None: detect_lanes on this frame, reusing the tracker's line mask
        self.H = None             # last accepted homography, carried by motion through failures
        self.fails = 0
        self.prev = None          # (BGR frame, feature mask, hist) of the previous frame
        self.refiner = None
        self.orb = cv2.ORB_create(nfeatures=params.motion.n_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.n = 0                # index of the next frame
        self.lost_n = 0           # frames since the track was lost (detection cadence)
        self.kept = deque(maxlen=params.backfill_max)   # frames kept while lost, for the backward fill

    def _detect(self, frame, mask):
        if self.detect_fn is not None:
            return self.detect_fn(frame)
        return detect_lanes(frame, self.exclude, self.lane_params, mask=mask)

    def _from_detection(self, frame, mask, valid):
        lanes = [d for d in self._detect(frame, mask) if d.status == "detected"]
        tried = []
        for d in lanes:
            r = self.refiner.refine(lane_homography(d.corners), mask, valid)
            tried.append(";".join(r.failures) or "ok")
            if r.accepted:
                return r, tried
        return None, tried or ["no_trusted_lane"]

    def _keep(self, idx, frame, mask, feat):
        """Keep a lost frame compactly: masks as packed bits, greyscale as lossless PNG."""
        _, png = cv2.imencode(".png", cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        self.kept.append((idx, mask.shape, np.packbits(mask > 0), np.packbits(feat > 0), png))

    def _backfill(self, H, frame, feat, valid):
        """Track backwards from the frame just locked (H, frame, feat) through the kept frames."""
        out = []
        later, later_feat = frame, feat
        fails = 0
        while self.kept:
            idx, shape, pm, pf, png = self.kept.pop()          # newest first
            n = shape[0] * shape[1]
            mask = np.unpackbits(pm)[:n].reshape(shape) * np.uint8(255)
            f = np.unpackbits(pf)[:n].reshape(shape) * np.uint8(255)
            grey = cv2.cvtColor(cv2.imdecode(png, cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR)
            M, met = estimate_motion(later, grey, later_feat, f, params=self.p.motion,
                                     orb=self.orb, matcher=self.matcher)
            prior = M @ H if M is not None else H
            prior = prior / prior[2, 2]
            r = self.refiner.refine(prior, mask, valid)
            if r.accepted:
                H, fails = r.H, 0
                out.append((idx, {"status": "tracked_back", "H": r.H, "reason": "", "metrics": r.metrics,
                                  "motion": met.get("status", ""), "index": idx, "backfill": []}))
            else:
                H, fails = prior, fails + 1
                if fails >= self.p.lost_after:
                    break
            later, later_feat = grey, f
        self.kept.clear()
        return out[::-1]

    def update(self, frame) -> dict:
        if self.refiner is None:
            self.refiner = _Refiner(frame.shape, self.p)
        idx = self.n
        self.n += 1
        floor = floor_mask(frame, self.lane_params)
        mask = white_line_mask(frame, self.exclude, self.lane_params, floor)
        valid = None if self.exclude is None else self.exclude == 0
        feat = floor.copy()
        if self.exclude is not None:
            feat[self.exclude > 0] = 0
        hist = _hist(frame)
        out = {"status": "none", "H": None, "reason": "", "metrics": {}, "index": idx, "backfill": []}

        cut = self.prev is not None and cv2.compareHist(self.prev[2], hist, cv2.HISTCMP_CORREL) < self.p.cut_min_hist_corr
        if cut:
            self.H, self.fails = None, 0
            self.kept.clear()           # frames before a cut belong to another shot
            self.lost_n = 0
        reasons = []
        if self.H is not None:
            M, met = estimate_motion(self.prev[0], frame, self.prev[1], feat, params=self.p.motion,
                                     orb=self.orb, matcher=self.matcher) if self.prev is not None else (None, {})
            prior = M @ self.H if M is not None else self.H
            prior = prior / prior[2, 2]
            out["motion"] = met.get("status", "")
            r = self.refiner.refine(prior, mask, valid)
            if r.accepted:
                self.H, self.fails = r.H, 0
                out.update(status="tracked", H=r.H, metrics=r.metrics)
            else:
                reasons.append("track:" + ";".join(r.failures))
                out["fail_metrics"] = r.metrics
                self.H = prior          # follow the camera through a short failure
                self.fails += 1
                if self.fails >= self.p.lost_after:
                    self.H = None
                    self.lost_n = 0
        if out["status"] == "none" and (self.H is None or cut):
            if self.lost_n % self.p.detect_every_lost == 0:
                r, tried = self._from_detection(frame, mask, valid)
                reasons.append(("cut;" if cut else "") + "detect:" + "|".join(tried))
                if r is not None:
                    self.H, self.fails = r.H, 0
                    out.update(status="detected", H=r.H, metrics=r.metrics)
            else:
                reasons.append(("cut;" if cut else "") + "lost")
            self.lost_n += 1
        if out["status"] == "none":
            self._keep(idx, frame, mask, feat)
        else:
            self.lost_n = 0
            if self.kept:
                out["backfill"] = self._backfill(out["H"], frame, feat, valid)
        out["reason"] = " ".join(reasons)
        self.prev = (frame, feat, hist)
        return out
