"""Frame access for RBL game videos."""
from pathlib import Path

import cv2
import numpy as np


def sample_frame_indices(n_frames: int, n_samples: int) -> np.ndarray:
    """n_samples frame indices spread evenly over the video (centre of each equal slice)."""
    step = n_frames / n_samples
    return (np.arange(n_samples) * step + step / 2).astype(int)


def extract_frames(video_path, indices, out_dir, prefix: str = "f") -> list[Path]:
    """Save the given frame indices as PNG files named <prefix>_<index:06d>.png. Returns the paths written."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened(), f"Cannot open {video_path}"
    written = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        p = out_dir / f"{prefix}_{int(idx):06d}.png"
        cv2.imwrite(str(p), frame)
        written.append(p)
    cap.release()
    return written


def frame_index_of(path) -> int:
    """Frame index from a file written by extract_frames."""
    return int(Path(path).stem.rsplit("_", 1)[1])
