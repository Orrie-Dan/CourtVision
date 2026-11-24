"""RBL per-frame lane detection (synthetic frames).

Real-frame accuracy is measured by scripts/rbl_lane_eval.py against manually clicked corners.
"""
import json

import cv2
import numpy as np

from courtvision.rbl.annotate import load_ground_truth, write_annotation_page
from courtvision.rbl.lane_detect import LaneDetectParams, _baseline_side, detect_lane, detect_lanes
from courtvision.rbl.venues import VENUES
from courtvision.rbl.video import frame_index_of, sample_frame_indices

VENUE = VENUES["bk_arena"]
WOOD, LANE, GREEN, WHITE = (220, 76, 20), (130, 75, 102), (200, 150, 70), (245, 5, 0)  # (V, S, H) for readability

# Lane in LANE_CORNER_ORDER (baseline_lower, baseline_upper, ft_upper, ft_lower); baseline on the left.
TRUTH = np.array([[300, 520], [420, 380], [800, 430], [690, 570]], np.float64)


def _bgr(vsh):
    v, s, h = vsh
    return cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()


def _frame(lane=TRUTH, apron=True, background=WOOD, mirror=False):
    img = np.full((720, 1280, 3), _bgr(background), np.uint8)
    if apron:  # out-of-bounds beyond the baseline (side 0 -> 1)
        b0, b1 = lane[0], lane[1]
        d = (b1 - b0) / np.linalg.norm(b1 - b0)
        out = np.array([d[1], -d[0]])  # points away from the lane for this orientation
        if out @ (lane.mean(0) - (b0 + b1) / 2) > 0:
            out = -out
        far = [b0 - 400 * d, b1 + 400 * d, b1 + 400 * d + 600 * out, b0 - 400 * d + 600 * out]
        cv2.fillPoly(img, [np.round(far).astype(np.int32)], _bgr(GREEN))
    cv2.polylines(img, [np.round(lane).astype(np.int32)], True, _bgr(WHITE), 6)
    cv2.fillPoly(img, [np.round(lane).astype(np.int32)], _bgr(LANE))
    if mirror:
        img = np.ascontiguousarray(img[:, ::-1])
    return img


def _mirror_corners(c):
    m = c.copy()
    m[:, 0] = 1279 - m[:, 0]
    return m


def test_detects_clean_lane_in_order():
    d = detect_lane(_frame(), VENUE)
    assert d.status == "detected", d.failures
    assert np.linalg.norm(d.corners - TRUTH, axis=1).max() < 2.0


def test_mirrored_view_keeps_corner_roles():
    """Basket on the right: the same physical corners must come back under the same names."""
    d = detect_lane(_frame(mirror=True), VENUE)
    assert d.status == "detected", d.failures
    assert np.linalg.norm(d.corners - _mirror_corners(TRUTH), axis=1).max() < 2.0


def test_player_splitting_the_lane():
    img = _frame()
    cv2.rectangle(img, (540, 300), (575, 650), _bgr(WHITE), -1)  # a player standing across the lane
    d = detect_lane(img, VENUE)
    assert d.status == "detected", d.failures
    assert d.metrics["pieces"] == 2
    assert np.linalg.norm(d.corners - TRUTH, axis=1).max() < 3.0


def test_no_lane():
    assert detect_lane(np.full((720, 1280, 3), _bgr(WOOD), np.uint8), VENUE).status == "none"


def test_dark_patch_without_wood_around_is_rejected():
    """Lane-coloured quad on a non-wood background (e.g. dark clothing in a huddle): no baseline cue."""
    d = detect_lane(_frame(apron=False, background=(60, 30, 0)), VENUE)
    assert d.status == "none"


def test_small_fragment_is_rejected():
    small = TRUTH.mean(0) + (TRUTH - TRUTH.mean(0)) * 0.2
    assert detect_lane(_frame(lane=small), VENUE).status == "none"


def test_lane_cut_by_frame_edge_is_partial():
    lane = TRUTH + [0, 165]  # free-throw-lower corner (y 735) below the frame
    d = detect_lane(_frame(lane=lane), VENUE)
    assert d.status in ("partial", "none")
    assert d.status != "detected"


def test_complete_lane_preferred_over_partial_and_both_returned():
    """Wide shot: a bigger lane cut by the right frame edge and a complete one. Both are returned,
    the complete one first, even though the partial one is larger."""
    near = TRUTH.mean(0) + (TRUTH - TRUTH.mean(0)) * 0.6 - [200, 0]          # complete, x 181-481
    far = TRUTH + [-170, 148]                                                 # touches the bottom edge
    left = _frame(lane=near)
    right = _frame(lane=far, mirror=True)                                     # basket on the right, x 649-1149
    img = np.hstack([left[:, :640], right[:, 640:]])
    lanes = detect_lanes(img, VENUE)
    assert [d.status for d in lanes] == ["detected", "partial"], [(d.status, d.failures) for d in lanes]
    assert lanes[1].metrics["quad_area_px"] > lanes[0].metrics["quad_area_px"]
    assert np.linalg.norm(lanes[0].corners - near, axis=1).max() < 2.0
    assert detect_lane(img, VENUE).status == "detected"


def test_strip_with_wood_on_one_side_only_is_rejected():
    """Lane-coloured strip on the edge of the court (sideline lettering, bench floor): wood beside one
    long side only, so no wood beside either 'lane line'."""
    img = np.full((720, 1280, 3), _bgr(WOOD), np.uint8)
    img[:300] = _bgr(GREEN)
    cv2.rectangle(img, (400, 210), (700, 299), _bgr(LANE), -1)
    d = detect_lane(img, VENUE)
    assert d.status == "none" and "no_wood_beside_lane_lines" in d.failures, (d.status, d.failures)


def test_small_lane_is_partial():
    small = TRUTH.mean(0) + (TRUTH - TRUTH.mean(0)) * 0.42  # shortest side ~66 px
    d = detect_lane(_frame(lane=small), VENUE)
    assert d.status == "partial" and "lane_too_small" in d.failures, (d.status, d.failures)


def test_baseline_side_rules():
    p = LaneDetectParams()
    assert _baseline_side(np.array([0.0, 0.16, 0.92, 0.87]), p) == 0      # player hides one lane line's wood
    assert _baseline_side(np.array([0.9, 0.85, 0.1, 0.8]), p) == 2
    assert _baseline_side(np.array([0.0, 0.0, 0.55, 0.62]), p) is None    # ambiguous pair contrast
    assert _baseline_side(np.array([1.0, 0.0, 0.45, 0.0]), p) is None     # low side of best pair has wood
    assert _baseline_side(np.array([np.nan, 0.9, np.nan, 0.0]), p) == 3   # one pair off-image
    assert _baseline_side(np.full(4, np.nan), p) is None


def test_sample_frame_indices():
    idx = sample_frame_indices(1000, 4)
    assert idx.tolist() == [125, 375, 625, 875]
    assert frame_index_of("frames/f_000375.png") == 375


def test_annotation_page_and_ground_truth(tmp_path):
    page = write_annotation_page([("bk_arena/12", _frame())], tmp_path / "gt.html")
    html = page.read_text(encoding="utf-8")
    assert '"key": "bk_arena/12"' in html and "Download JSON" in html
    gt_file = tmp_path / "gt.json"
    gt_file.write_text(json.dumps({"bk_arena/12": TRUTH.tolist(), "petit_stade/7": None}))
    gt = load_ground_truth(gt_file)
    assert gt[("bk_arena", 12)] == TRUTH.tolist() and gt[("petit_stade", 7)] is None
