"""White-line FIBA lane detector on synthetic frames (no per-court colour settings).

Real-frame accuracy is measured by scripts/rbl_lane_eval.py --detector lines.
"""
import cv2
import numpy as np
import pytest

from courtvision import fiba_court as fc
from courtvision.line_lane_detect import detect_lane, detect_lanes

W, H_IMG = 1280, 720
# Image positions of the lane centreline corners (model order: baseline -y, baseline +y, ft +y, ft -y).
# Baseline on the left, camera on the -y sideline, roughly like a broadcast main camera.
LANE_IMG = np.array([[300, 560], [430, 400], [800, 440], [700, 600]], np.float64)
WOOD, APRON, PAINT, WHITE = (120, 180, 230), (70, 150, 40), (130, 110, 90), (245, 245, 245)  # BGR


def _homography(lane_img=LANE_IMG):
    return cv2.getPerspectiveTransform(fc.LANE_CENTRE_CORNERS.astype(np.float32), lane_img.astype(np.float32))


def _project(H, pts):
    p = np.column_stack([pts, np.ones(len(pts))]) @ H.T
    return p[:, :2] / p[:, 2:]


SHIFT = 4  # sub-pixel drawing: coordinates in 1/16 px


def _poly(H, pts):
    return np.round(_project(H, np.asarray(pts, float)) * (1 << SHIFT)).astype(np.int32)


def _expected(H):
    c = _project(H, fc.PAINTED_LANE_CORNERS)
    # LANE_CORNER_ORDER with "upper" = the lane line with the smaller image y
    if (c[1, 1] + c[2, 1]) / 2 > (c[0, 1] + c[3, 1]) / 2:
        c = c[[1, 0, 3, 2]]
    return c


def _frame(H, paint=PAINT, apron=APRON, floor=WOOD, distractor=False, mirror=False, line_px=4):
    img = np.full((H_IMG, W, 3), apron, np.uint8)
    # textured "crowd" band at the top: must not produce lines
    rng = np.random.default_rng(1)
    img[:120] = rng.integers(0, 255, (120, W, 3), dtype=np.uint8)
    court = [(0, -fc.HALF_W), (0, fc.HALF_W), (14, fc.HALF_W), (14, -fc.HALF_W)]
    cv2.fillPoly(img, [_poly(H, court)], floor, cv2.LINE_AA, SHIFT)
    if paint is not None:
        cv2.fillPoly(img, [_poly(H, fc.PAINTED_LANE_CORNERS)], paint, cv2.LINE_AA, SHIFT)
    if distractor:  # lane-sized sponsor panel in the paint colour, away from any other court line
        cv2.fillPoly(img, [_poly(H, [(8.5, -6.0), (8.5, -2.0), (12.5, -2.0), (12.5, -6.0)])], (200, 60, 30), cv2.LINE_AA, SHIFT)
    for pts in fc.model_lines(0.05).values():
        cv2.polylines(img, [_poly(H, pts)], False, WHITE, line_px, cv2.LINE_AA, SHIFT)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    if mirror:
        img = np.ascontiguousarray(img[:, ::-1])
    return img


def _mirror(c):
    m = c.copy()
    m[:, 0] = W - 1 - m[:, 0]
    return m


def _check(d, truth, tol=4.0):  # measured 0.2-3.6 px on these renderings (4 px anti-aliased lines)
    assert d.status == "detected", (d.status, d.failures, d.metrics)
    err = np.linalg.norm(d.corners - truth, axis=1)
    assert err.max() <= tol, (err, d.metrics)


def test_painted_lane():
    H = _homography()
    _check(detect_lane(_frame(H)), _expected(H))


def test_unpainted_lane():
    H = _homography()
    _check(detect_lane(_frame(H, paint=None)), _expected(H))


def test_lane_same_colour_as_apron():
    H = _homography()
    _check(detect_lane(_frame(H, paint=APRON)), _expected(H))


def test_mirrored_view_names_corners_consistently():
    H = _homography()
    _check(detect_lane(_frame(H, mirror=True)), _mirror(_expected(H)))  # mirroring keeps image y


def test_sponsor_panel_is_not_a_lane():
    H = _homography()
    lanes = detect_lanes(_frame(H, distractor=True))
    assert lanes, "no lane"
    _check(lanes[0], _expected(H))
    panel = _project(H, np.array([(10.5, -4.0)]))[0]
    assert all(not cv2.pointPolygonTest(x.corners.astype(np.float32), tuple(map(float, panel)), False) >= 0
               for x in lanes)


def test_baseline_found_by_model_not_by_colour():
    """Same lane quad, baseline on the other side: corner names must follow the court lines."""
    flipped = LANE_IMG[[3, 2, 1, 0]]  # baseline now on the right
    H = _homography(flipped)
    _check(detect_lane(_frame(H)), _expected(H))


@pytest.mark.parametrize("floor", [WOOD, (200, 200, 205), (60, 60, 160)])
def test_floor_colour_does_not_matter(floor):
    H = _homography()
    _check(detect_lane(_frame(H, floor=floor, paint=None)), _expected(H))


def test_view_from_below_is_rejected():
    """Flipped upside down, the court plane's horizon lies below the lane: a ceiling, not a floor."""
    H = _homography()
    img = np.ascontiguousarray(_frame(H)[::-1])
    assert [d for d in detect_lanes(img) if d.status == "detected"] == []


def test_no_court_no_lane():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (H_IMG, W, 3), dtype=np.uint8)
    assert detect_lanes(img) == []


def test_quad_ok_matches_numpy_checks():
    """_quad_ok (plain floats, for speed) must accept exactly the quads the original numpy checks did."""
    from courtvision.gating import is_convex_quad
    from courtvision.line_lane_detect import _quad_ok
    rng = np.random.default_rng(0)
    min_side, min_area = 20.0, 2500.0
    n_ok = 0
    for _ in range(20000):
        q = rng.uniform(-150, 1430, (4, 2)) if rng.random() < 0.5 else \
            np.array([640, 360]) + rng.uniform(-80, 80, (4, 2))  # small quads near the limits
        sides = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
        want = bool(is_convex_quad(q) and sides.min() >= min_side
                    and abs(cv2.contourArea(q.astype(np.float32))) >= min_area)
        got = _quad_ok(*[tuple(map(float, p)) for p in q], min_side, min_area)
        assert got == want, q
        n_ok += want
    assert 500 < n_ok < 19500  # both outcomes exercised
