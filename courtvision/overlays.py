"""Broadcast graphics found automatically per video (score bug, channel logos), no boxes to set by hand.

The camera pans, zooms and cuts, so court, crowd and players move across the frame; graphics stay at the
same pixels. Pixels that are an edge in a large share of frames sampled over the whole game are graphics.
Each cluster of such pixels is replaced by its padded bounding box, so the plain inside of a score bug is
also excluded.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .rbl.video import sample_frame_indices


@dataclass(frozen=True)
class OverlayParams:
    n_frames: int = 80
    canny_low: int = 60
    canny_high: int = 150
    edge_dilate_px: int = 3          # tolerate 1-2 px jitter (video compression, scaled graphics)
    min_edge_frac: float = 0.35      # graphics shown in at least this share of frames (not during replays)
    max_value_diff: float = 12.0     # grey level within this of the pixel's median = "looks the same"
    min_component_px: int = 30
    pad_px: int = 6
    max_box_frac: float = 0.25       # a "graphic" bigger than this share of the frame is not one


def static_edge_frequency(frames, params: OverlayParams = OverlayParams()) -> np.ndarray:
    """Per-pixel share of frames in which the pixel is (near) an edge AND has its usual (median) colour.
    Crowd and court texture also give edges in most frames, but their values change as the camera
    moves; a graphic looks the same every time it is shown."""
    grey = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames])
    med = np.median(grey, axis=0)
    k = np.ones((params.edge_dilate_px, params.edge_dilate_px), np.uint8)
    acc = np.zeros(med.shape, np.float32)
    for g in grey:
        e = cv2.dilate(cv2.Canny(g, params.canny_low, params.canny_high), k) > 0
        same = np.abs(g.astype(np.float32) - med) <= params.max_value_diff
        acc += e & same
    return acc / len(frames)


def overlay_mask_from_frames(frames, params: OverlayParams = OverlayParams()) -> np.ndarray:
    """uint8 mask, 255 over the static graphics of these frames (sampled over one video)."""
    freq = static_edge_frequency(frames, params)
    h, w = freq.shape
    static = (freq >= params.min_edge_frac).astype(np.uint8)
    # join the letters of one graphic into one cluster
    static = cv2.morphologyEx(static, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(static, connectivity=8)
    out = np.zeros((h, w), np.uint8)
    p = params.pad_px
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        if area < params.min_component_px or bw * bh > params.max_box_frac * h * w:
            continue
        out[max(y - p, 0):min(y + bh + p, h), max(x - p, 0):min(x + bw + p, w)] = 255
    return out


def overlay_mask_for_video(video_path, params: OverlayParams = OverlayParams()) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened(), f"Cannot open {video_path}"
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for idx in sample_frame_indices(n, params.n_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, f = cap.read()
        if ok:
            frames.append(f)
    cap.release()
    return overlay_mask_from_frames(frames, params)
