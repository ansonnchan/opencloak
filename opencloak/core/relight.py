import cv2
import numpy as np

from opencloak.core.background import push_pull


def local_gain(
    frame: np.ndarray,
    plate: np.ndarray,
    around: np.ndarray,
    scale: float,
    max_change: float,
    channel_spread: float,
) -> np.ndarray | None:
    """HxWx3 float gain that brings the plate to the live picture, measured where `around`
    (room the camera sees now) and filled in smoothly over the rest, the hidden area included.
    None when nothing could be measured."""
    h, w = frame.shape[:2]
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    f = cv2.resize(frame, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    p = cv2.resize(plate, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    # whole cells only: a cell the person touches would average them in
    ok = cv2.resize(around.view(np.uint8) * 255, size, interpolation=cv2.INTER_AREA) == 255
    ok &= (f > 8).all(2) & (f < 247).all(2) & (p > 8).all(2) & (p < 247).all(2)
    r = f / np.maximum(p, 1.0)
    # re-toning scales every channel about alike, and not by much; anything else is a thing
    # that moved (a bag, a held object), not light
    ok &= (r >= 1 - max_change).all(2) & (r <= 1 + max_change).all(2)
    ok &= r.max(2) - r.min(2) <= channel_spread
    if not ok.any():
        return None
    # a faint "no change" everywhere: far from anything measured the gain settles at 1, where
    # push-pull alone would leave zeros
    wt = ok.astype(np.float32) + 1e-3
    r[~ok] = 1.0
    filled = push_pull(r * wt[..., None], wt).astype(np.float32)
    return cv2.resize(filled, (w, h), interpolation=cv2.INTER_LINEAR)
