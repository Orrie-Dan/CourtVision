"""Court tracker on synthetic full-court frames (no video needed).

Real-footage behaviour is measured by scripts/rbl_track_check.py.
"""
import cv2
import numpy as np
import pytest

from courtvision import fiba_court as fc
from courtvision.court_tracker import CourtTracker, TrackParams, _Refiner, lane_homography
from courtvision.rbl.lane_detect import LaneDetection

W, H_IMG = 1280, 720
WOOD, APRON, WHITE = (120, 180, 230), (70, 150, 40), (245, 245, 245)
SHIFT = 4
# Lane view: image positions of the near lane's centreline corners (same camera as test_line_lane).
LANE_IMG = np.array([[300, 560], [430, 400], [800, 440], [700, 600]], np.float64)


def _lane_view():
    return cv2.getPerspectiveTransform(fc.LANE_CENTRE_CORNERS.astype(np.float32), LANE_IMG.astype(np.float32))


def _pan(H, dx, dy=0.0, zoom=1.0):
    """The same court seen after an image-space pan/zoom about the frame centre (camera rotation ~ this)."""
    c = np.array([[zoom, 0, (1 - zoom) * W / 2 + dx], [0, zoom, (1 - zoom) * H_IMG / 2 + dy], [0, 0, 1]])
    return c @ H


def _project(H, pts):
    p = np.column_stack([pts, np.ones(len(pts))]) @ H.T
    return p[:, :2] / p[:, 2:]


def _poly(H, pts):
    return np.round(_project(H, np.asarray(pts, float)) * (1 << SHIFT)).astype(np.int32)


def _frame(H, seed=1):
    img = np.full((H_IMG, W, 3), APRON, np.uint8)
    rng = np.random.default_rng(seed)
    img[:110] = rng.integers(0, 255, (110, W, 3), dtype=np.uint8)   # textured crowd
    court = [(0, -fc.HALF_W), (0, fc.HALF_W), (fc.COURT_LEN, fc.HALF_W), (fc.COURT_LEN, -fc.HALF_W)]
    cv2.fillPoly(img, [_poly(H, court)], WOOD, cv2.LINE_AA, SHIFT)
    # Floor texture painted ON THE COURT (fixed seed) and warped into the view, so it moves with the court
    # and ORB can measure the camera motion. 40 texture px per metre, margin 2 m around the court.
    ppm, m = 40.0, 2.0
    tex = np.random.default_rng(7).normal(0, 14, (int((fc.HALF_W * 2 + 2 * m) * ppm), int((fc.COURT_LEN + 2 * m) * ppm)))
    tex = cv2.GaussianBlur(tex.astype(np.float32), (0, 0), 1.5)
    tex_to_court = np.array([[1 / ppm, 0, -m], [0, 1 / ppm, -fc.HALF_W - m], [0, 0, 1]])
    grain = cv2.warpPerspective(tex, H @ tex_to_court, (W, H_IMG))
    img = np.clip(img.astype(np.float32) + grain[..., None], 0, 255).astype(np.uint8)
    for pts in fc.full_court_lines(0.05).values():
        cv2.polylines(img, [_poly(H, pts)], False, WHITE, 4, cv2.LINE_AA, SHIFT)
    return cv2.GaussianBlur(img, (3, 3), 0)


def _err(Ha, Hb, pts=None):
    """Max image distance between the two homographies over the in-frame court line points."""
    pts = np.vstack(list(fc.full_court_lines(0.5).values())) if pts is None else pts
    a, b = _project(Ha, pts), _project(Hb, pts)
    inside = (a[:, 0] >= 0) & (a[:, 0] < W) & (a[:, 1] >= 0) & (a[:, 1] < H_IMG)
    return float(np.linalg.norm(a[inside] - b[inside], axis=1).max())


def _white(img):
    from courtvision.line_lane_detect import white_line_mask
    return white_line_mask(img)


@pytest.mark.parametrize("view", ["lane", "midcourt"])
def test_refine_recovers_perturbed_homography(view):
    H = _lane_view() if view == "lane" else _pan(_lane_view(), -700, 40)  # midcourt: lane out of frame
    img = _frame(H)
    prior = _pan(H, 9, -6, 1.02)          # ~10-20 px off
    assert _err(H, prior) > 8
    r = _Refiner(img.shape, TrackParams()).refine(prior, _white(img))
    assert r.accepted, (r.failures, r.metrics)
    assert _err(H, r.H) < 2.5, r.metrics


def test_midcourt_view_has_no_lane_in_frame():
    """Guards the test above: the mid-court view really shows no lane corner."""
    H = _pan(_lane_view(), -700, 40)
    for lane in (fc.PAINTED_LANE_CORNERS, np.column_stack([fc.COURT_LEN - fc.PAINTED_LANE_CORNERS[:, 0],
                                                           fc.PAINTED_LANE_CORNERS[:, 1]])):
        c = _project(H, lane)
        assert not ((c[:, 0] >= 0) & (c[:, 0] < W) & (c[:, 1] >= 0) & (c[:, 1] < H_IMG)).all()


def test_wrong_prior_is_rejected():
    """A prior far off (beyond the search window) must not be accepted on whatever lines it meets."""
    H = _lane_view()
    img = _frame(H)
    r = _Refiner(img.shape, TrackParams()).refine(_pan(H, 0, 0, 0.6), _white(img))
    assert not r.accepted


def test_no_court_is_rejected():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (H_IMG, W, 3), dtype=np.uint8)
    r = _Refiner(img.shape, TrackParams()).refine(_lane_view(), _white(img))
    assert not r.accepted


def _fake_detector(H):
    corners = _project(H, fc.PAINTED_LANE_CORNERS)
    return lambda frame: [LaneDetection("detected", corners, [], {"score_m": 50.0})]


def test_tracker_follows_pan_from_lane_to_midcourt():
    """Initialised from a lane, then a 10-step pan to mid-court where no lane is visible: every frame tracked."""
    H0 = _lane_view()
    calls = []

    def detect(frame):
        calls.append(1)
        return _fake_detector(H0)(frame)

    tr = CourtTracker(detect_fn=detect)
    for i in range(11):
        H = _pan(H0, -70 * i, 4 * i, 1 + 0.01 * i)
        out = tr.update(_frame(H, seed=100 + i))  # crowd changes every frame (it moves with the camera)
        assert out["status"] == ("detected" if i == 0 else "tracked"), (i, out["reason"], out["metrics"])
        assert _err(H, out["H"]) < 3.0, (i, out["metrics"])
    assert len(calls) == 1


def test_tracker_rejects_false_lane_that_does_not_fit_the_court():
    """A lane-shaped detection in the wrong place (e.g. a backboard) must fail the full-court check."""
    H = _lane_view()
    wrong = _project(_pan(H, 250, -180, 0.7), fc.PAINTED_LANE_CORNERS)
    tr = CourtTracker(detect_fn=lambda f: [LaneDetection("detected", wrong, [], {"score_m": 23.0})])
    out = tr.update(_frame(H))
    assert out["status"] == "none", out


def test_lane_homography_maps_painted_corners():
    H = _lane_view()
    c = _project(H, fc.PAINTED_LANE_CORNERS)
    assert np.allclose(_project(lane_homography(c), fc.PAINTED_LANE_CORNERS), c, atol=1e-3)


def _scripted_detector(state):
    """Fake lane detector: returns the lane of state["H"] when state["lane"] is True (lane in view)."""
    calls = []

    def detect(frame):
        calls.append(state["i"])
        return _fake_detector(state["H"])(frame) if state["lane"] else []
    return detect, calls


def test_backfill_covers_shot_that_starts_at_midcourt():
    """Pan from mid-court (no lane) to the lane: detection finds the lane late, and the backward fill gives
    every earlier frame of the shot a correct homography. Detection runs on every 3rd lost frame only."""
    H0 = _lane_view()
    state = {"lane": False, "H": None, "i": None}
    detect, calls = _scripted_detector(state)
    tr = CourtTracker(detect_fn=detect)
    views, results = [], {}
    for i, k in enumerate(range(10, -1, -1)):
        H = _pan(H0, -70 * k, 4 * k, 1 + 0.01 * k)
        views.append(H)
        state.update(lane=k <= 1, H=H, i=i)
        out = tr.update(_frame(H, seed=100 + k))
        assert out["index"] == i
        results[i] = out
        for j, r in out["backfill"]:
            assert results[j]["status"] == "none"
            results[j] = r
    assert calls == [0, 3, 6, 9]                       # lost: detect on frames 0, 3, 6, then found at 9
    assert results[9]["status"] == "detected" and results[10]["status"] == "tracked"
    for i in range(9):
        assert results[i]["status"] == "tracked_back", (i, results[i]["reason"])
        assert _err(views[i], results[i]["H"]) < 3.0, (i, results[i]["metrics"])


def test_backfill_stops_at_a_cut():
    """Frames before a shot cut belong to another shot and must not be backfilled."""
    H0 = _lane_view()
    state = {"lane": False, "H": None, "i": None}
    detect, _ = _scripted_detector(state)
    tr = CourtTracker(detect_fn=detect, params=TrackParams(detect_every_lost=1))
    other = np.random.default_rng(5).integers(0, 255, (H_IMG, W, 3), dtype=np.uint8)   # not a court
    backfilled = []
    for i in range(3):
        state.update(i=i)
        backfilled += tr.update(other)["backfill"]
    for i, k in enumerate([2, 1, 0], start=3):
        H = _pan(H0, -70 * k)
        state.update(lane=k == 0, H=H, i=i)
        out = tr.update(_frame(H, seed=200 + k))
        backfilled += out["backfill"]
        if i == 3:
            assert out["reason"].startswith("cut;") and [e[0] for e in tr.kept] == [3]
    assert out["status"] == "detected"
    assert sorted(j for j, _ in backfilled) == [3, 4]
