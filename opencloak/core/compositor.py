import cv2
import numpy as np


def distance_to(mask: np.ndarray) -> np.ndarray:
    """Per-pixel distance (px) to the nearest True pixel; 0 inside the mask."""
    # one distance transform covers grow + feather; big dilation kernels were ~35 ms at 720p
    outside = (~mask).astype(np.uint8)
    return cv2.distanceTransform(outside, cv2.DIST_L2, cv2.DIST_MASK_5)


def grow(dist: np.ndarray, px: float) -> np.ndarray:
    """Mask grown by px pixels."""
    return dist <= px


def soft_alpha(dist: np.ndarray, grow_px: float, feather_px: float) -> np.ndarray:
    """1 inside the grown mask, fading linearly to 0 over feather_px beyond it."""
    if feather_px <= 0:
        return grow(dist, grow_px).astype(np.float32)
    ramp = (grow_px + feather_px - dist) * (1.0 / feather_px)
    return cv2.min(cv2.max(ramp, 0.0), 1.0)


def blend(frame: np.ndarray, plate: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """alpha=1 shows the plate, alpha=0 shows the frame."""
    return cv2.blendLinear(plate, frame, alpha, 1.0 - alpha)
