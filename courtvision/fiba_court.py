"""FIBA court line model (Official Basketball Rules 2024, art. 2), one half court.

Court coordinates in metres, origin at the middle of the baseline's *inner* edge (the court side of the
line), x pointing into the court along the lane, y across the court. Lines are 5 cm wide; FIBA measures the
court from the inner edges of the boundary lines and the lane (restricted area) to the outer edges of its
lines. Model lines below are line *centrelines*; `PAINTED_LANE_CORNERS` are the corners of the area inside
the lane lines (inner edges), the convention of the lane ground truth.
"""
import numpy as np

LINE_W = 0.05
HALF_W = 7.5                 # half court width (inner edges of the sidelines)
HALF_LEN = 14.0              # half court length (baseline inner edge to the centre line's centre)
LANE_HALF_W = 2.45           # lane is 4.9 m wide, to the outer edges of the lane lines
LANE_LEN = 5.8               # baseline inner edge -> outer edge of the free-throw line
FT_RADIUS = 1.8              # free-throw semicircle, to the outer edge
BASKET_X = 1.575             # basket centre from the baseline inner edge
NO_CHARGE_R = 1.25           # no-charge semicircle, to the inner edge
NO_CHARGE_END_X = 1.2        # its straight parts end here (0.375 m from the basket centre line)
THREE_R = 6.75               # 3-point arc, to the outer edge
THREE_SIDE_Y = 6.6           # 3-point straight parts, 0.9 m from the sidelines (outer edge)

_h = LINE_W / 2
BASELINE_X = -_h
LANE_Y = LANE_HALF_W - _h
FT_X = LANE_LEN - _h

# Lane centreline corners in LANE_CORNER_ORDER: (baseline_lower, baseline_upper, ft_upper, ft_lower).
# "upper" is resolved from image y by the detector; the model is symmetric in y.
LANE_CENTRE_CORNERS = np.array([[BASELINE_X, -LANE_Y], [BASELINE_X, LANE_Y], [FT_X, LANE_Y], [FT_X, -LANE_Y]])
PAINTED_LANE_CORNERS = np.array([[0.0, -(LANE_HALF_W - LINE_W)], [0.0, LANE_HALF_W - LINE_W],
                                 [LANE_LEN - LINE_W, LANE_HALF_W - LINE_W], [LANE_LEN - LINE_W, -(LANE_HALF_W - LINE_W)]])


def _segment(p, q, step):
    p, q = np.asarray(p, float), np.asarray(q, float)
    n = max(int(np.ceil(np.linalg.norm(q - p) / step)), 1)
    return p + np.outer(np.linspace(0, 1, n + 1), q - p)


def _arc(c, r, a0, a1, step):
    n = max(int(np.ceil(r * abs(a1 - a0) / step)), 2)
    a = np.linspace(a0, a1, n + 1)
    return np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)])


def model_lines(step: float = 0.1) -> dict:
    """{name: (N, 2) points along the line centreline}. The inner half of the free-throw circle is left
    out (dashed or absent on many courts)."""
    ft_r = FT_RADIUS - _h
    nc_r = NO_CHARGE_R + _h
    three_r = THREE_R - _h
    three_y = THREE_SIDE_Y - _h
    three_x = BASKET_X + np.sqrt(three_r ** 2 - three_y ** 2)
    a3 = np.arctan2(three_y, three_x - BASKET_X)
    return {
        "baseline": _segment((BASELINE_X, -HALF_W), (BASELINE_X, HALF_W), step),
        "lane_lower": _segment((0, -LANE_Y), (FT_X, -LANE_Y), step),
        "lane_upper": _segment((0, LANE_Y), (FT_X, LANE_Y), step),
        "free_throw": _segment((FT_X, -LANE_Y), (FT_X, LANE_Y), step),
        "ft_circle": _arc((FT_X, 0), ft_r, -np.pi / 2, np.pi / 2, step),
        "no_charge": np.vstack([_segment((NO_CHARGE_END_X, -nc_r), (BASKET_X, -nc_r), step),
                                _arc((BASKET_X, 0), nc_r, -np.pi / 2, np.pi / 2, step),
                                _segment((BASKET_X, nc_r), (NO_CHARGE_END_X, nc_r), step)]),
        "three_point": np.vstack([_segment((0, -three_y), (three_x, -three_y), step),
                                  _arc((BASKET_X, 0), three_r, -a3, a3, step),
                                  _segment((three_x, three_y), (0, three_y), step)]),
    }


COURT_LEN = 2 * HALF_LEN     # baseline inner edge to the other baseline's inner edge


def full_court_lines(step: float = 0.1) -> dict:
    """{name: (N, 2) points} for the whole court in the same frame as `model_lines` (x = 0 at the near
    baseline's inner edge, the far baseline at x = COURT_LEN): both halves' markings (the far half is the
    near half mirrored, x -> COURT_LEN - x), both sidelines, the centre line and the centre circle."""
    sy = HALF_W + _h
    out = {}
    for name, q in model_lines(step).items():
        out[name] = q
        out["far_" + name] = np.column_stack([COURT_LEN - q[:, 0], q[:, 1]])
    out["sideline_neg"] = _segment((BASELINE_X, -sy), (COURT_LEN - BASELINE_X, -sy), step)
    out["sideline_pos"] = _segment((BASELINE_X, sy), (COURT_LEN - BASELINE_X, sy), step)
    out["centre_line"] = _segment((HALF_LEN, -HALF_W), (HALF_LEN, HALF_W), step)
    out["centre_circle"] = _arc((HALF_LEN, 0), FT_RADIUS - _h, 0, 2 * np.pi, step)
    return out
