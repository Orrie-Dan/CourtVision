"""Per-frame detection of the painted FIBA lane in RBL broadcast frames.

Every frame is handled independently: no propagation and no manual seed. The lane is a solid painted
rectangle (4.9 x 5.8 m) on light wood, so it is found by colour, then fitted as a quadrilateral:

1. Mask the venue's lane colour, blank the broadcast overlays, close small gaps (white lines inside
   the lane, thin occlusions).
2. For each large connected component (plus nearby pieces when a player splits the lane): convex
   hull -> 4-vertex polygon -> refit each side as the dominant line (RANSAC) among the boundary pixels
   near it -> corners = intersections of adjacent sides.
3. Keep plausible quadrilaterals (convex, filled, sensible size, side ratios and angles).
4. Orientation: wood floor lies just outside the free-throw line and both lane lines, never outside
   the baseline (out-of-bounds colour differs per venue end, so it is not used). The baseline /
   free-throw pair is the opposite pair with the clearly larger wood contrast; the baseline is its
   low-wood side. At least one lane line must have wood beside it (the lane lies inside the court).
   The upper lane line is the remaining side with the smaller image y.
5. Status "partial" (corners not trusted) if the lane touches the frame or an overlay, or is too small.
   `detect_lanes` returns every lane (both ends in wide shots), complete ones first.

Corners are returned in the package's LANE_CORNER_ORDER (baseline_lower, baseline_upper, ft_upper,
ft_lower) and are corners of the *painted area* (inner edge of the white boundary line).
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..gating import is_convex_quad
from ..geometry import intersect, line_from_fit
from .venues import Venue


@dataclass(frozen=True)
class LaneDetectParams:
    open_px: int = 7                 # speckle removal (crowd, clothing) before gaps are closed
    close_px: int = 15               # bridges white lines inside the lane and thin occlusions
    min_area_frac: float = 0.003     # component area bounds, fraction of the frame
    max_area_frac: float = 0.30
    min_piece_frac: float = 0.0004   # smaller pieces are never merged into a lane candidate
    merge_px: int = 121              # pieces within ~half this distance (a player's width) may be merged
    side_search_px: float = 20.0     # boundary pixels within this distance of a rough side are candidates
    side_inlier_px: float = 2.0      # RANSAC inlier distance for the side line
    ransac_iters: int = 200
    min_side_points: int = 12
    min_side_support: float = 0.3    # inliers must cover >= this fraction of the side length (in px)
    min_fill: float = 0.75           # component area / quad area
    min_side_px: float = 25.0
    max_opposite_ratio: float = 3.0  # longer / shorter of each pair of opposite sides
    min_angle_deg: float = 25.0      # interior angles
    max_angle_deg: float = 155.0
    border_margin_px: float = 3.0    # a corner this close to the frame or an overlay -> partial
    min_quad_area_px: float = 6000.0  # smaller quads are fragments or not the main camera
    outside_offset_px: tuple = (8, 20)  # band just outside a side, sampled for wood
    max_baseline_wood: float = 0.25  # the baseline side has (almost) no wood outside it
    min_pair_contrast: float = 0.3   # wood contrast between baseline and free-throw sides
    min_pair_margin: float = 0.15    # ... must clearly exceed the contrast between the lane lines
    min_laneline_wood: float = 0.4   # wood beside at least one lane line (lane lies inside the court)
    min_trusted_side_px: float = 80.0  # shorter sides -> corners reported but status "partial"


@dataclass
class LaneDetection:
    status: str                      # "detected" | "partial" | "none"
    corners: np.ndarray | None       # (4, 2) in LANE_CORNER_ORDER, None if status == "none"
    failures: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


def overlay_mask(shape, overlays) -> np.ndarray:
    """uint8 mask, 255 inside the overlay boxes (fractions of the frame)."""
    h, w = shape[:2]
    m = np.zeros((h, w), np.uint8)
    for x0, y0, x1, y1 in overlays:
        m[int(y0 * h):int(np.ceil(y1 * h)), int(x0 * w):int(np.ceil(x1 * w))] = 255
    return m


def colour_mask(hsv, lo, hi) -> np.ndarray:
    return cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))


def lane_mask(frame, venue: Venue, params: LaneDetectParams = LaneDetectParams()) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m = colour_mask(hsv, venue.lane_hsv_lo, venue.lane_hsv_hi)
    m[overlay_mask(m.shape, venue.overlays) > 0] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((params.open_px, params.open_px), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((params.close_px, params.close_px), np.uint8))


def _interior_angles(q) -> np.ndarray:
    a = np.roll(q, 1, axis=0) - q
    b = np.roll(q, -1, axis=0) - q
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _hull_quad(contour) -> np.ndarray | None:
    hull = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)
    for eps in np.linspace(0.01, 0.12, 23):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float64)
        if len(approx) < 4:
            return None
    return None


def _ransac_line(pts, inlier_px: float, iters: int, rng):
    """Dominant line through pts. Returns (origin, unit direction, inlier mask) or None."""
    best = None
    for _ in range(iters):
        a, b = pts[rng.choice(len(pts), 2, replace=False)]
        d = b - a
        n = np.linalg.norm(d)
        if n < 5:
            continue
        dist = np.abs(d[0] * (pts[:, 1] - a[1]) - d[1] * (pts[:, 0] - a[0])) / n
        inl = dist <= inlier_px
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 2:
        return None
    vx, vy, x0, y0 = cv2.fitLine(pts[best].astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    return (x0, y0), (vx, vy), best


def _refit_quad(quad, boundary, params: LaneDetectParams):
    """Refit each side as the dominant straight line among nearby boundary pixels (robust to players
    occluding part of the side); corners = intersections of adjacent sides."""
    rng = np.random.default_rng(0)
    lines = []
    for i in range(4):
        p, q = quad[i], quad[(i + 1) % 4]
        d = q - p
        n = np.linalg.norm(d)
        t = ((boundary - p) @ d) / n ** 2
        dist = np.abs(d[0] * (boundary[:, 1] - p[1]) - d[1] * (boundary[:, 0] - p[0])) / n
        pts = boundary[(dist <= params.side_search_px) & (t > -0.1) & (t < 1.1)]
        if len(pts) < params.min_side_points:
            return None
        fit = _ransac_line(pts, params.side_inlier_px, params.ransac_iters, rng)
        if fit is None or fit[2].sum() < max(params.min_side_points, params.min_side_support * n):
            return None
        lines.append(line_from_fit(fit[0], fit[1]))
    try:
        return np.array([intersect(lines[i - 1], lines[i]) for i in range(4)])  # corner i = side i-1 ∩ side i
    except ValueError:
        return None


def _quad_failures(quad, area, params: LaneDetectParams) -> tuple[list, dict]:
    if not is_convex_quad(quad):
        return ["not_convex"], {}
    sides = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    quad_area = abs(cv2.contourArea(quad.astype(np.float32)))
    fill = area / quad_area
    ratios = (max(sides[0], sides[2]) / min(sides[0], sides[2]), max(sides[1], sides[3]) / min(sides[1], sides[3]))
    ang = _interior_angles(quad)
    met = {"fill": round(float(fill), 3), "min_side_px": round(float(sides.min()), 1),
           "opposite_ratio": round(float(max(ratios)), 2), "min_angle": round(float(ang.min()), 1),
           "max_angle": round(float(ang.max()), 1), "quad_area_px": round(float(quad_area))}
    fails = []
    if quad_area < params.min_quad_area_px:
        fails.append("too_small")
    if fill < params.min_fill:
        fails.append("low_fill")
    if sides.min() < params.min_side_px:
        fails.append("side_too_short")
    if max(ratios) > params.max_opposite_ratio:
        fails.append("opposite_sides_mismatch")
    if ang.min() < params.min_angle_deg or ang.max() > params.max_angle_deg:
        fails.append("implausible_angle")
    return fails, met


def _outside_fractions(quad, mask, params: LaneDetectParams) -> np.ndarray:
    """Fraction of `mask` pixels in a band just outside each side (side i runs from corner i to i+1).
    NaN for a side whose band is mostly outside the image."""
    h, w = mask.shape
    centre = quad.mean(0)
    fr = np.full(4, np.nan)
    for i in range(4):
        p, q = quad[i], quad[(i + 1) % 4]
        d = (q - p) / np.linalg.norm(q - p)
        nrm = np.array([-d[1], d[0]])
        if nrm @ ((p + q) / 2 - centre) < 0:
            nrm = -nrm
        ts = np.linspace(0.15, 0.85, 25)
        offs = np.arange(params.outside_offset_px[0], params.outside_offset_px[1] + 1, 2)
        pts = (p + np.outer(ts, q - p))[:, None, :] + offs[None, :, None] * nrm
        pts = np.round(pts.reshape(-1, 2)).astype(int)
        ok = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
        if ok.mean() >= 0.5:
            fr[i] = (mask[pts[ok, 1], pts[ok, 0]] > 0).mean()
    return fr


def _baseline_side(wood_frac, params: LaneDetectParams):
    """Index of the baseline side from the wood fraction outside each side, or None if unclear.

    Baseline and free-throw line are opposite sides with (near) zero vs mostly wood outside them;
    the two lane lines both have wood (unless players stand there). So the baseline pair is the
    opposite pair with the clearly larger wood contrast, and the baseline is its low-wood side.
    """
    contrast = [abs(wood_frac[i] - wood_frac[i + 2]) for i in (0, 1)]  # NaN if a side is off-image
    if np.isnan(contrast).all():
        return None
    i = int(np.nanargmax(contrast))
    other = contrast[1 - i]
    if contrast[i] < params.min_pair_contrast or (not np.isnan(other) and contrast[i] - other < params.min_pair_margin):
        return None
    b = i if wood_frac[i] < wood_frac[i + 2] else i + 2
    return b if wood_frac[b] <= params.max_baseline_wood else None


def _near_excluded(quad, shape, overlays, margin) -> bool:
    h, w = shape[:2]
    if ((quad[:, 0] < margin) | (quad[:, 0] > w - 1 - margin) |
            (quad[:, 1] < margin) | (quad[:, 1] > h - 1 - margin)).any():
        return True
    for x0, y0, x1, y1 in overlays:
        if ((quad[:, 0] > x0 * w - margin) & (quad[:, 0] < x1 * w + margin) &
                (quad[:, 1] > y0 * h - margin) & (quad[:, 1] < y1 * h + margin)).any():
            return True
    return False


def _touches_excluded(mask_component, shape, overlays, margin) -> bool:
    """True if the component reaches the frame border or an overlay box (lane may continue past it)."""
    h, w = shape[:2]
    m = int(margin) + 1
    if mask_component[:m].any() or mask_component[-m:].any() or mask_component[:, :m].any() or mask_component[:, -m:].any():
        return True
    grown = cv2.dilate(overlay_mask(shape, overlays), np.ones((2 * m + 1, 2 * m + 1), np.uint8))
    return bool((mask_component & (grown > 0)).any())


def _fit_region(region, params: LaneDetectParams):
    """Quad fit of a binary region (may be several pieces). Returns (quad, failures, metrics)."""
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = np.vstack(contours)
    quad = _hull_quad(pts)
    if quad is None:
        return None, ["not_quad"], {}
    refit = _refit_quad(quad, pts.reshape(-1, 2).astype(np.float64), params)
    if refit is None:
        return None, ["side_fit_failed"], {}
    inside = np.zeros_like(region)
    cv2.fillConvexPoly(inside, np.round(refit).astype(np.int32), 1)
    fails, met = _quad_failures(refit, int((region & inside).sum()), params)
    return refit, fails, met


def _quad_iou(a, b) -> float:
    a32, b32 = np.asarray(a, np.float32), np.asarray(b, np.float32)
    inter, _ = cv2.intersectConvexConvex(a32, b32)
    union = abs(cv2.contourArea(a32)) + abs(cv2.contourArea(b32)) - inter
    return float(inter / union) if union > 0 else 0.0


def detect_lanes(frame, venue: Venue, params: LaneDetectParams = LaneDetectParams()) -> list[LaneDetection]:
    """Every lane found in the frame (wide shots show both ends), best first: complete lanes before
    partial or small ones, then by size x fill. Empty list if none."""
    return _detect_all(frame, venue, params)[0]


def detect_lane(frame, venue: Venue, params: LaneDetectParams = LaneDetectParams()) -> LaneDetection:
    """The best lane in the frame (see detect_lanes), or status "none" with the failure reasons."""
    lanes, failures = _detect_all(frame, venue, params)
    return lanes[0] if lanes else LaneDetection("none", None, failures, {})


def _detect_all(frame, venue: Venue, params: LaneDetectParams):
    """(lanes best first, failure reasons if no lane was found)."""
    h, w = frame.shape[:2]
    mask = lane_mask(frame, venue, params)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    piece_min = params.min_piece_frac * w * h
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    wood = np.zeros((h, w), np.uint8)
    for lo, hi in venue.wood_hsv:
        wood |= colour_mask(hsv, lo, hi)
    found = []
    for k in range(1, n):
        if not params.min_area_frac * w * h <= areas[k] <= params.max_area_frac * w * h:
            continue
        region = (labels == k).astype(np.uint8)
        quad, fails, met = _fit_region(region, params)
        # A player standing across the lane splits it: greedily add nearby pieces, largest first,
        # keeping each addition only if the joined region still fits a plausible, well-filled quad.
        near = cv2.dilate(region, np.ones((params.merge_px, params.merge_px), np.uint8))
        cand = [j for j in np.unique(labels[near > 0]) if j not in (0, k) and areas[j] >= piece_min]
        for j in sorted(cand, key=lambda j: -areas[j]):
            trial = region | (labels == j).astype(np.uint8)
            q2, f2, m2 = _fit_region(trial, params)
            if not f2 and (fails or m2["quad_area_px"] * m2["fill"] > met["quad_area_px"] * met["fill"]):
                region, quad, fails, met = trial, q2, f2, m2
        if fails:
            found.append(LaneDetection("none", None, fails, met))
            continue
        met["pieces"] = int(len(np.unique(labels[region > 0])))
        found.append(_orient(quad, region, met, wood, frame.shape, venue, params))

    lanes = [d for d in found if d.status != "none"]
    lanes.sort(key=lambda d: (d.status != "detected", -d.metrics["quad_area_px"] * d.metrics["fill"]))
    kept = []  # seeds that merged the same pieces give the same lane: keep the best of overlapping ones
    for d in lanes:
        if all(_quad_iou(d.corners, o.corners) < 0.3 for o in kept):
            kept.append(d)
    failures = [] if kept else (sorted({f for d in found for f in d.failures}) or ["no_component"])
    return kept, failures


def _orient(quad, region, met, wood, shape, venue: Venue, params: LaneDetectParams) -> LaneDetection:
    """Name the corners of a fitted quad and decide its status."""
    # Orientation: wood lies outside the free-throw line and both lane lines, never outside the baseline.
    wf = _outside_fractions(quad, wood, params)
    met["outside_wood"] = [None if np.isnan(x) else round(float(x), 2) for x in wf]
    b = _baseline_side(wf, params)
    if b is None:
        return LaneDetection("none", None, ["orientation_unclear"], met)
    # A real lane lies inside the court: wood beside at least one lane line (both may be occluded by
    # players only rarely). Rejects lane-coloured strips, lettering and clothing with wood on one side.
    lane_line_wood = wf[[(b + 1) % 4, (b + 3) % 4]]
    if not np.nanmax(lane_line_wood, initial=-1.0) >= params.min_laneline_wood:
        return LaneDetection("none", None, ["no_wood_beside_lane_lines"], met)

    # Side b runs corner b -> b+1. Its neighbours are the lane lines; the FT line is side b+2.
    s_prev, s_next = (b - 1) % 4, (b + 1) % 4
    mid_y = [(quad[s, 1] + quad[(s + 1) % 4, 1]) / 2 for s in range(4)]
    upper, lower = (s_prev, s_next) if mid_y[s_prev] < mid_y[s_next] else (s_next, s_prev)
    ft = (b + 2) % 4
    corners = np.array([_shared(quad, b, lower), _shared(quad, b, upper),
                        _shared(quad, ft, upper), _shared(quad, ft, lower)])

    fails = []
    if (_near_excluded(corners, shape, venue.overlays, params.border_margin_px)
            or _touches_excluded(region, shape, venue.overlays, params.border_margin_px)):
        fails.append("touches_frame_or_overlay")
    # Short sides leave few boundary pixels for the side fits: corners are found but not trusted.
    if met["min_side_px"] < params.min_trusted_side_px:
        fails.append("lane_too_small")
    return LaneDetection("partial" if fails else "detected", corners, fails, met)


def _shared(quad, s1, s2) -> np.ndarray:
    """Corner shared by sides s1 and s2 (side i runs from corner i to corner i+1)."""
    common = {s1, (s1 + 1) % 4} & {s2, (s2 + 1) % 4}
    assert len(common) == 1, "sides are not adjacent"
    return quad[common.pop()]
