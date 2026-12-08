from collections import deque

import cv2
import numpy as np


def drop_small_blobs(mask: np.ndarray, min_area_frac: float) -> np.ndarray:
    """Remove connected blobs smaller than min_area_frac of the frame."""
    # the selfie model throws off small false-positive specks away from the body
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask
    min_area = min_area_frac * mask.size
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False  # label 0 is the background
    return keep[labels]


class MaskHistory:
    """Union of the last n masks."""

    def __init__(self, n: int):
        # the mask lags fast moves by a frame or two; covering where you just were hides the trail
        self._masks: deque[np.ndarray] = deque(maxlen=max(1, n))

    def push(self, mask: np.ndarray) -> np.ndarray:
        self._masks.append(mask)
        out = self._masks[0].copy()
        for m in list(self._masks)[1:]:
            out |= m
        return out

    def clear(self) -> None:
        self._masks.clear()
