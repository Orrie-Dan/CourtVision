"""Per-frame FIBA lane detection from the white court lines, with no colour settings per court.

The lane is painted on some courts and not on others, and on some floors its paint matches the area
outside the court, so the paint colour is not used. Instead:

1. White-line mask: thin bright structures (top-hat of the V channel) with low saturation.
2. Lines: probabilistic Hough on the mask, collinear segments merged, each line refit to the mask pixels
   along it.
3. Lane hypotheses: two roughly opposite lines and two lines crossing both form a quadrilateral; every
   side must be covered by white-line pixels between its corners.
4. Verification: for each hypothesis and each choice of baseline side, the homography from the FIBA lane
   to the quad projects the whole half-court line model (lane, free-throw semicircle, no-charge arc,
   baseline, 3-point line). Score = metres of model line that land on white-line pixels, minus white found
   just beside the projected lines (a solid white area is not a line). This picks the lane among other
   quadrilaterals (sponsor panels, the 3-point corner) and tells the baseline from the free-throw line.
5. Corners are reported for the painted area (inner edges of the lane lines and of the free-throw line,
   court side of the baseline), in LANE_CORNER_ORDER, like the colour detector.

Only inputs: the frame and an optional mask of pixels to ignore (broadcast graphics).
"""
from dataclasses import dataclass

import cv2
import numpy as np

from . import fiba_court as fc
from .geometry import intersect, line_from_fit
from .rbl.lane_detect import LaneDetection, _quad_iou


@dataclass(frozen=True)
class LineLaneParams:
    tophat_px: int = 9               # structures thinner than this are line candidates
    min_tophat: int = 14             # whiter than the local floor by at least this (min channel, 0-255)
    floor_win_px: int = 21           # floor = smooth: local std of V (lines removed) below floor_max_std
    floor_max_std: float = 8.0
    floor_min_area_frac: float = 0.03
    floor_close_px: int = 31         # joins floor pieces split by lines/players
    floor_grow_px: int = 21
    floor_sample_box: tuple = (0.55, 0.85, 0.15, 0.85)  # (y0, y1, x0, x1) fractions: mostly floor in main shots
    floor_colour_min_frac: float = 0.02  # a colour bin this common in the sample box is a floor colour
    smooth_min_area_frac: float = 0.002  # smooth patches between spectators are smaller than this
    smooth_grow_px: int = 25
    max_sat: int = 90                # court lines are white
    hough_threshold: int = 30
    min_seg_px: int = 30
    max_seg_gap: int = 5
    merge_angle_deg: float = 2.0     # segments within this angle and distance belong to one line
    merge_dist_px: float = 4.0
    fit_band_px: float = 4.0         # mask pixels this close to a line are used to refit it
    extent_margin_px: float = 30.0   # ... and no further than this beyond the line's segments
    max_lines: int = 50              # strongest lines kept for hypotheses
    min_line_px: int = 40            # mask pixels supporting a kept line
    max_opposite_angle_deg: float = 45.0   # opposite lane sides are roughly parallel in the image
    min_cross_angle_deg: float = 12.0      # adjacent lane sides
    hit_px: int = 2                  # a model point counts if a mask pixel lies within this distance
    min_side_support: float = 0.5    # fraction of each lane side (in frame) covered by mask pixels
    min_side_px: float = 20.0
    min_quad_area_px: float = 2500.0
    corner_slack_px: float = 150.0   # hypothesis corners may lie this far outside the frame (partial lanes)
    model_step_m: float = 0.1
    beside_m: float = 0.3            # "beside the line" offset in court metres
    beside_weight: float = 0.5
    min_score_m: float = 22.0        # confirmed model line (metres) for a lane to be reported
    max_horizon_tilt_deg: float = 30.0  # broadcast cameras barely roll: the court's horizon is near level
    other_end_tol_m: float = 6.0     # a second lane's centre within this of the far lane's, in the first's coords
    border_margin_px: float = 3.0
    min_trusted_side_px: float = 80.0


def _floor_coloured(frame, smooth, params: LineLaneParams) -> np.ndarray:
    """uint8 0/1: pixels whose colour is common among the smooth pixels of the frame's lower middle band.
    Colours are binned coarsely in Lab and each frequent bin also accepts its neighbours (shading)."""
    h, w = smooth.shape
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    qL, qa, qb = lab[..., 0] // 32, lab[..., 1] // 8, lab[..., 2] // 8
    idx = (qL.astype(np.int32) * 32 + qa) * 32 + qb
    y0, y1, x0, x1 = params.floor_sample_box
    band = np.zeros((h, w), bool)
    band[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = True
    sample = idx[band & (smooth > 0)]
    if len(sample) == 0:
        return np.zeros((h, w), np.uint8)
    hist = np.bincount(sample, minlength=8 * 32 * 32).reshape(8, 32, 32)
    sel = hist >= params.floor_colour_min_frac * len(sample)
    grown = np.zeros_like(sel)
    padded = np.pad(sel, 1)
    for dl in range(3):
        for da in range(3):
            for db in range(3):
                grown |= padded[dl:dl + 8, da:da + 32, db:db + 32]
    return grown.ravel()[idx].astype(np.uint8)


def floor_mask(frame, params: LineLaneParams = LineLaneParams()) -> np.ndarray:
    """uint8 mask (255) of the court floor without colour settings: large regions that are smooth once
    thin lines are removed (crowd, seats and benches are textured). Painted areas and the apron are
    smooth too and are included; players are holes that the closing fills."""
    v = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[..., 2]
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (params.tophat_px, params.tophat_px))
    base = cv2.morphologyEx(cv2.morphologyEx(v, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k).astype(np.float32)
    win = (params.floor_win_px, params.floor_win_px)
    mu = cv2.blur(base, win)
    sd = np.sqrt(np.maximum(cv2.blur(base * base, win) - mu * mu, 0))
    smooth = (sd < params.floor_max_std).astype(np.uint8)
    # Plain walls and banners are smooth too. Their colour usually differs from the floor's, and the floor
    # colours are learnt from this frame: in a main-camera shot the lower middle of the frame is floor.
    floorish = smooth & _floor_coloured(frame, smooth, params)
    # Floor pieces split only by thin structures (lines, the textured band at a colour edge, players) are
    # joined by a closing; the floor is the largest joined region.
    c = params.floor_close_px
    joined = cv2.morphologyEx(floorish, cv2.MORPH_CLOSE, np.ones((c, c), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    out = np.zeros(v.shape, np.uint8)
    if n < 2:
        return out
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[k, cv2.CC_STAT_AREA] < params.floor_min_area_frac * v.size:
        return out
    # The floor seen from a broadcast camera is one convex region (the court plane cut by the frame and
    # the ad boards); its hull also covers the lines and players inside it.
    ys, xs = np.nonzero((lab == k) & (floorish > 0))
    hull = cv2.convexHull(np.column_stack([xs, ys]).astype(np.int32))
    cv2.fillConvexPoly(out, hull, 255)
    # Boundary lines (baseline, sideline) lie on the colour edge just outside the smooth floor pixels.
    g = params.floor_grow_px
    out = cv2.dilate(out, np.ones((g, g), np.uint8))
    # Where walls join the hull, it also covers crowd: additionally keep only pixels on or next to a
    # sizeable smooth area (a line at a paint | wood edge sits in a textured band ~floor_win_px/2 wide).
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(smooth, connectivity=8)
    big = np.isin(lab2, np.flatnonzero(st2[:, cv2.CC_STAT_AREA] >= params.smooth_min_area_frac * v.size)[1:])
    g = params.smooth_grow_px
    near = cv2.dilate(big.astype(np.uint8), np.ones((g, g), np.uint8))
    # A boundary line between the floor and a surround of another colour (a coloured apron, painted art)
    # has a textured band on both sides: the smooth test is blind up to a window width from each edge of
    # the line, so the line can be further than smooth_grow_px from any smooth pixel. It still borders the
    # floor itself on one side, so pixels within that reach of the floor's own smooth pixels are kept too.
    # Walls and crowd only get the tighter margin above.
    r = 2 * params.floor_win_px - 1
    floor_core = ((lab == k) & (floorish > 0)).astype(np.uint8)
    near |= cv2.dilate(floor_core, np.ones((r, r), np.uint8))
    out[near == 0] = 0
    return out


def white_line_mask(frame, exclude=None, params: LineLaneParams = LineLaneParams(), floor=None) -> np.ndarray:
    """uint8 mask (255) of white court-line pixels on the floor. `floor`: a precomputed floor_mask(frame)
    (callers that also need the floor mask pass it to avoid computing it twice)."""
    # Whiteness = darkest channel: high only where all channels are high. A white line on light,
    # saturated wood has the wood's brightness (V) but not its saturation, so a top-hat on V misses it.
    white = frame.min(axis=2)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (params.tophat_px, params.tophat_px))
    top = cv2.morphologyEx(white, cv2.MORPH_TOPHAT, k)
    sat = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[..., 1]
    m = ((top >= params.min_tophat) & (sat <= params.max_sat)).astype(np.uint8) * 255
    m[(floor_mask(frame, params) if floor is None else floor) == 0] = 0
    if exclude is not None:
        m[exclude > 0] = 0
    return m


# ---------------------------------------------------------------- lines

def _norm_line(l):
    l = np.asarray(l, np.float64)
    return l / np.hypot(l[0], l[1])


def _line_angle(l) -> float:
    """Direction angle of the line in [0, pi)."""
    return float(np.arctan2(l[0], -l[1]) % np.pi)


def _angle_diff(a, b) -> float:
    d = abs(a - b) % np.pi
    return min(d, np.pi - d)


def _fit_to_pixels(line, pix, band):
    """Refit `line` to the pixels within `band` of it. Returns (line, n_pixels) or (None, 0)."""
    d = np.abs(pix @ line[:2] + line[2])
    near = pix[d <= band]
    if len(near) < 2:
        return None, 0
    vx, vy, x0, y0 = cv2.fitLine(near.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    return _norm_line(line_from_fit((x0, y0), (vx, vy))), len(near)


def extract_lines(mask, params: LineLaneParams = LineLaneParams()) -> list[np.ndarray]:
    """Normalised homogeneous lines (a, b, c with a^2 + b^2 = 1), strongest first."""
    seg = cv2.HoughLinesP(mask, 1, np.pi / 360, params.hough_threshold,
                          minLineLength=params.min_seg_px, maxLineGap=params.max_seg_gap)
    if seg is None:
        return []
    seg = seg.reshape(-1, 4).astype(np.float64)
    seg = seg[np.argsort(-np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1]))]
    tol = np.radians(params.merge_angle_deg)
    clusters = []  # [line, angle, segment end points]
    for x0, y0, x1, y1 in seg:
        l = _norm_line(np.cross([x0, y0, 1.0], [x1, y1, 1.0]))
        a = _line_angle(l)
        for c in clusters:
            if (_angle_diff(a, c[1]) <= tol and abs(c[0] @ [x0, y0, 1]) <= params.merge_dist_px
                    and abs(c[0] @ [x1, y1, 1]) <= params.merge_dist_px):
                c[2] += [(x0, y0), (x1, y1)]
                break
        else:
            clusters.append([l, a, [(x0, y0), (x1, y1)]])
    ys, xs = np.nonzero(mask)
    pix_all = np.column_stack([xs, ys]).astype(np.float64)
    fitted = []
    for l, _, ends in clusters:
        # Only pixels along the stretch the segments cover: white pixels far along the same infinite line
        # (another marking, a player) would tilt the fit.
        u = np.array([-l[1], l[0]])
        t_ends = np.asarray(ends) @ u
        t = pix_all @ u
        m = params.extent_margin_px
        pix = pix_all[(t >= t_ends.min() - m) & (t <= t_ends.max() + m)]
        for band in (params.fit_band_px, params.fit_band_px / 2, params.fit_band_px / 2):  # narrowing: re-centre on the line itself
            l2, n = _fit_to_pixels(l, pix, band)
            if l2 is None:
                break
            l = l2
        if l2 is None:
            continue
        # A painted line is tight: few mask pixels just beside it. Scattered bright texture (crowd, logos)
        # spreads evenly, so it gains little from on-minus-beside.
        d = np.abs(pix @ l[:2] + l[2])
        b = params.fit_band_px
        quality = int((d <= b).sum() - ((d > b + 2) & (d <= 2 * b + 2)).sum())
        if quality >= params.min_line_px:
            fitted.append((quality, l))
    fitted.sort(key=lambda t: -t[0])
    out = []
    for n, l in fitted:  # clusters that converged onto the same line
        a = _line_angle(l)
        if all(not (_angle_diff(a, _line_angle(o)) <= tol and abs(o[2] - l[2] * np.sign(o[:2] @ l[:2])) <= params.merge_dist_px)
               for o in out):
            out.append(l)
        if len(out) >= params.max_lines:
            break
    return out


# ---------------------------------------------------------------- hypotheses

class _Scorer:
    """Projects the FIBA line model through candidate homographies and scores it on the mask."""

    def __init__(self, mask, exclude, params: LineLaneParams):
        self.p = params
        self.h, self.w = mask.shape
        k = 2 * params.hit_px + 1
        self.hit = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
        self.valid = np.ones(mask.shape, bool) if exclude is None else exclude == 0
        lines = fc.model_lines(params.model_step_m)
        self.names = list(lines)
        pts, nrm, idx = [], [], []
        for i, name in enumerate(self.names):
            q = lines[name]
            t = np.gradient(q, axis=0)
            t /= np.linalg.norm(t, axis=1, keepdims=True)
            pts.append(q)
            nrm.append(np.column_stack([-t[:, 1], t[:, 0]]))
            idx.append(np.full(len(q), i))
        self.pts = np.vstack(pts)
        nrm = np.vstack(nrm)
        self.idx = np.concatenate(idx)
        b = params.beside_m
        self.all = np.vstack([self.pts, self.pts + b * nrm, self.pts - b * nrm])
        self.all_h = np.column_stack([self.all, np.ones(len(self.all))])
        self.lane_idx = [self.names.index(n) for n in ("baseline", "lane_lower", "lane_upper", "free_throw")]

    def _sample(self, img, xy):
        x, y = np.round(xy[:, 0]).astype(int), np.round(xy[:, 1]).astype(int)
        inside = (x >= 0) & (x < self.w) & (y >= 0) & (y < self.h)
        ok = np.zeros(len(xy), bool)
        ok[inside] = self.valid[y[inside], x[inside]]
        val = np.zeros(len(xy), bool)
        val[ok] = img[y[ok], x[ok]]
        return ok, val

    def score(self, H):
        """(score in metres, per-model-line hit fraction) or (None, None) if H is degenerate."""
        proj = self.all_h @ H.T
        wq = proj[:, 2]
        corner_w = (np.column_stack([fc.LANE_CENTRE_CORNERS, np.ones(4)]) @ H.T)[:, 2]
        sign = np.sign(corner_w)
        if not (sign == sign[0]).all():
            return None, None
        front = wq * sign[0] > 1e-9
        xy = np.full((len(proj), 2), -1e9)
        xy[front] = proj[front, :2] / wq[front, None]
        ok, hit = self._sample(self.hit, xy)
        n = len(self.pts)
        on_ok, on_hit = ok[:n], hit[:n]
        b1, b2 = hit[n:2 * n] & ok[n:2 * n], hit[2 * n:] & ok[2 * n:]
        net = on_hit.astype(float) - self.p.beside_weight * (b1.astype(float) + b2)
        net[~on_ok] = 0
        frac = {}
        for i, name in enumerate(self.names):
            sel = (self.idx == i) & on_ok
            frac[name] = round(float(on_hit[sel].mean()), 2) if sel.any() else None
        return float(net.sum() * self.p.model_step_m), frac


def _side_support(hit, valid, p, q, step=2.0):
    # Called ~10^4 times per frame on short arrays: written to avoid numpy's per-call overhead
    # (linspace, norm, mean), with the same arithmetic as np.linspace / .mean().
    h, w = hit.shape
    dx, dy = float(q[0] - p[0]), float(q[1] - p[1])
    n = max(int(np.sqrt(dx * dx + dy * dy) / step), 2)
    t = np.arange(n) * (0.9 / (n - 1)) + 0.05
    t[-1] = 0.95
    x = np.round(p[0] + t * dx).astype(int)
    y = np.round(p[1] + t * dy).astype(int)
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    if np.count_nonzero(inside) / n < 0.3:
        return None
    x, y = x[inside], y[inside]
    ok = valid[y, x]
    n_ok = np.count_nonzero(ok)
    if n_ok < 3:
        return None
    return np.count_nonzero(hit[y[ok], x[ok]]) / n_ok


def _quad_ok(p0, p1, p2, p3, min_side, min_area) -> bool:
    """Convex (all edge cross products one sign), every side >= min_side, area >= min_area. Same tests as
    gating.is_convex_quad plus the side and area limits, in plain floats: this runs for every candidate quad
    (tens of thousands per frame), where numpy's per-call overhead on 4 points dominated the detector."""
    e0x, e0y = p1[0] - p0[0], p1[1] - p0[1]
    e1x, e1y = p2[0] - p1[0], p2[1] - p1[1]
    e2x, e2y = p3[0] - p2[0], p3[1] - p2[1]
    e3x, e3y = p0[0] - p3[0], p0[1] - p3[1]
    c0 = e0x * e1y - e0y * e1x
    c1 = e1x * e2y - e1y * e2x
    c2 = e2x * e3y - e2y * e3x
    c3 = e3x * e0y - e3y * e0x
    if not ((c0 > 0 and c1 > 0 and c2 > 0 and c3 > 0) or (c0 < 0 and c1 < 0 and c2 < 0 and c3 < 0)):
        return False
    m2 = min_side * min_side
    if min(e0x * e0x + e0y * e0y, e1x * e1x + e1y * e1y, e2x * e2x + e2y * e2y, e3x * e3x + e3y * e3y) < m2:
        return False
    area = 0.5 * abs(p0[0] * p1[1] - p1[0] * p0[1] + p1[0] * p2[1] - p2[0] * p1[1]
                     + p2[0] * p3[1] - p3[0] * p2[1] + p3[0] * p0[1] - p0[0] * p3[1])
    return area >= max(min_area, 1.0)


def _candidate_quads(lines, scorer: _Scorer, params: LineLaneParams):
    """Yield (quad corners (4, 2), side lines) for plausible, line-supported quadrilaterals."""
    n = len(lines)
    ang = [_line_angle(l) for l in lines]
    opp = np.radians(params.max_opposite_angle_deg)
    cross = np.radians(params.min_cross_angle_deg)
    w, h = scorer.w, scorer.h
    s = params.corner_slack_px
    pts = {}
    for i in range(n):
        for j in range(i + 1, n):
            if _angle_diff(ang[i], ang[j]) >= cross:
                try:
                    pt = intersect(lines[i], lines[j])
                except ValueError:
                    continue
                if -s <= pt[0] <= w - 1 + s and -s <= pt[1] <= h - 1 + s:
                    pts[(i, j)] = pts[(j, i)] = pt
    fpts = {k: (float(v[0]), float(v[1])) for k, v in pts.items()}
    min_side, min_area = params.min_side_px, params.min_quad_area_px
    support = {}

    def side_ok(k, a, b):  # side on line k between its crossings with lines a and b
        key = (k, min(a, b), max(a, b))
        if key not in support:
            support[key] = _side_support(scorer.hit, scorer.valid, pts[(k, a)], pts[(k, b)])
        v = support[key]
        return v is not None and v >= params.min_side_support

    for a in range(n):
        for b in range(a + 1, n):
            if _angle_diff(ang[a], ang[b]) > opp:
                continue
            crossers = [c for c in range(n) if c not in (a, b) and (a, c) in pts and (b, c) in pts]
            for ci, c in enumerate(crossers):
                for d in crossers[ci + 1:]:
                    if min(c, d) < a or _angle_diff(ang[c], ang[d]) > opp:
                        continue  # each quad once: the pair holding the smallest line index is (a, b)
                    if not _quad_ok(fpts[(a, c)], fpts[(c, b)], fpts[(b, d)], fpts[(d, a)], min_side, min_area):
                        continue
                    if not (side_ok(c, a, b) and side_ok(b, c, d) and side_ok(d, b, a) and side_ok(a, d, c)):
                        continue
                    q = np.array([pts[(a, c)], pts[(c, b)], pts[(b, d)], pts[(d, a)]])
                    yield q, (lines[c], lines[b], lines[d], lines[a])


def _other_end(H_primary, img, params: LineLaneParams) -> bool:
    """True if the quad's centre lies where the primary lane's homography puts the far lane (x ~ 25 m)."""
    c = np.linalg.inv(H_primary) @ np.append(img.mean(axis=0), 1.0)
    if abs(c[2]) < 1e-12:
        return False
    x, y = c[:2] / c[2]
    far_x = 2 * fc.HALF_LEN - fc.LANE_LEN / 2
    return abs(x - far_x) <= params.other_end_tol_m and abs(y) <= params.other_end_tol_m


def _camera_above_floor(H, img, params: LineLaneParams) -> bool:
    """A broadcast camera looks down at the floor with little roll: the court plane's vanishing line
    (horizon) is roughly level and lies above the lane in the image. A quad on the ceiling (roof trusses
    seen from below) or one that only fits a strongly rolled view fails this."""
    horizon = np.linalg.inv(H).T @ np.array([0.0, 0.0, 1.0])
    a, b, _ = horizon
    if abs(b) < 1e-12:
        return False  # vertical horizon
    if np.degrees(np.arctan(abs(a / b))) > params.max_horizon_tilt_deg:
        return False
    centre = np.append(img.mean(axis=0), 1.0)
    # the lane centre must be on the same side of the horizon as the bottom of the image (direction +y)
    return np.sign(horizon @ centre) == np.sign(b)


def _best_labelling(q, scorer: _Scorer):
    """Try each side as the baseline. Returns (score, corners in model order, H, frac) or None."""
    best = None
    for s in range(4):
        img = np.roll(q, -s, axis=0)  # img[0], img[1] = baseline ends; img[2], img[3] = free-throw ends
        H = cv2.getPerspectiveTransform(fc.LANE_CENTRE_CORNERS.astype(np.float32), img.astype(np.float32))
        if not _camera_above_floor(H, img, scorer.p):
            continue
        sc, frac = scorer.score(H)
        if sc is not None and (best is None or sc > best[0]):
            best = (sc, img, H, frac)
    return best


def _name_corners(img, H):
    """Painted-area corners in LANE_CORNER_ORDER, upper = lane line with the smaller image y."""
    pc = cv2.perspectiveTransform(fc.PAINTED_LANE_CORNERS.reshape(-1, 1, 2), H).reshape(4, 2)
    # model order: baseline_a, baseline_b, ft_b, ft_a (side 1 joins baseline_b and ft_b)
    if (img[1, 1] + img[2, 1]) / 2 > (img[0, 1] + img[3, 1]) / 2:
        pc = pc[[1, 0, 3, 2]]
    return pc


def detect_lanes(frame, exclude=None, params: LineLaneParams = LineLaneParams(), mask=None) -> list[LaneDetection]:
    """Every lane found (wide shots show both ends), best first; empty list if none. `mask`: a precomputed
    white_line_mask(frame, exclude, params) (callers that already have it skip recomputing it)."""
    return _detect_all(frame, exclude, params, mask)[0]


def detect_lane(frame, exclude=None, params: LineLaneParams = LineLaneParams()) -> LaneDetection:
    lanes, failures = _detect_all(frame, exclude, params)
    return lanes[0] if lanes else LaneDetection("none", None, failures, {})


def _detect_all(frame, exclude, params: LineLaneParams, mask=None):
    if mask is None:
        mask = white_line_mask(frame, exclude, params)
    lines = extract_lines(mask, params)
    if len(lines) < 4:
        return [], ["too_few_lines"]
    scorer = _Scorer(mask, exclude, params)
    scored = []
    n_quads = 0
    for q, _ in _candidate_quads(lines, scorer, params):
        n_quads += 1
        r = _best_labelling(q, scorer)
        if r is not None:
            scored.append(r)
    if not scored:
        return [], ["no_supported_quad"]
    scored.sort(key=lambda r: -r[0])
    kept = []
    for sc, img, H, frac in scored:
        if sc < params.min_score_m:
            break
        if any(_quad_iou(img, k[1]) >= 0.3 for k in kept):
            continue
        if kept and not _other_end(kept[0][2], img, params):
            continue  # one court per frame: a second lane can only be the far end
        kept.append((sc, img, H, frac))
    if not kept:
        return [], [f"low_score ({scored[0][0]:.1f} m)"]
    h, w = frame.shape[:2]
    out = []
    for sc, img, H, frac in kept:
        corners = _name_corners(img, H)
        sides = np.linalg.norm(np.roll(img, -1, axis=0) - img, axis=1)
        met = {"score_m": round(sc, 1), "line_hits": frac, "n_lines": len(lines), "n_quads": n_quads,
               "min_side_px": round(float(sides.min()), 1)}
        fails = []
        m = params.border_margin_px
        if ((corners[:, 0] < m) | (corners[:, 0] > w - 1 - m) | (corners[:, 1] < m) | (corners[:, 1] > h - 1 - m)).any():
            fails.append("corner_outside_frame")
        elif exclude is not None:
            xi, yi = np.round(corners[:, 0]).astype(int), np.round(corners[:, 1]).astype(int)
            if (exclude[yi, xi] > 0).any():
                fails.append("corner_under_overlay")
        if sides.min() < params.min_trusted_side_px:
            fails.append("lane_too_small")
        out.append(LaneDetection("partial" if fails else "detected", corners, fails, met))
    out.sort(key=lambda d: (d.status != "detected", -d.metrics["score_m"]))
    return out, []
