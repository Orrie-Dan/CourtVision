"""Per-venue settings: the only manual inputs of RBL lane detection.

Colour ranges are OpenCV HSV (H 0-179, S/V 0-255), measured on main-camera frames of the listed
games (2026-11-24). Overlay boxes are fractions of the frame (x0, y0, x1, y1) and cover the OSN
broadcast graphics, which sit at fixed positions.
"""
from dataclasses import dataclass
from pathlib import Path

from ..config import KAGGLE_WORKING

RBL_DATA = Path(__file__).resolve().parents[2] / "courtvision_data" / "rbl"
if not RBL_DATA.parent.exists() and KAGGLE_WORKING.exists():
    RBL_DATA = KAGGLE_WORKING / "courtvision_data" / "rbl"

# OSN graphics, identical at both venues: score bug (bottom centre), OSN logo (top right),
# sponsor logo (bottom right).
OSN_OVERLAYS = (
    (0.325, 0.880, 0.675, 0.980),
    (0.900, 0.020, 0.975, 0.090),
    (0.895, 0.895, 0.975, 0.965),
)


@dataclass(frozen=True)
class Venue:
    name: str
    video: str                    # file name in RBL_DATA
    lane_hsv_lo: tuple
    lane_hsv_hi: tuple
    wood_hsv: tuple                  # in-bounds wood floor: one or more ((lo), (hi)) HSV ranges
    overlays: tuple = OSN_OVERLAYS
    note: str = ""

    @property
    def video_path(self) -> Path:
        return RBL_DATA / self.video


VENUES = {
    "bk_arena": Venue(
        "bk_arena", "20260805_VYEK0nB0Gds.mp4",
        lane_hsv_lo=(96, 40, 60), lane_hsv_hi=(112, 160, 210),
        wood_hsv=(((5, 15, 140), (28, 140, 255)),   # wood ~H20 S76 V220
                  ((0, 0, 170), (179, 25, 255))),   # pale wood under the lights (S < 15)
        note="Patriots vs REG, 2026-08-05. Lane painted dark slate grey (~H102 S75 V130).",
    ),
    "petit_stade": Venue(
        "petit_stade", "20260814_kAj-de7qp5Q.mp4",
        lane_hsv_lo=(112, 65, 55), lane_hsv_hi=(124, 175, 165),
        wood_hsv=(((0, 0, 140), (179, 50, 255)),),
        note="APR vs RSSB Tigers G5, 2026-08-14. Lane painted navy (~H117 S112 V110); wood nearly grey "
             "(S<45). The floor behind one baseline and at the bench is the same navy as the lane, so "
             "lane selection relies on shape and on wood around three of its sides.",
    ),
}
