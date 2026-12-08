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


def split_by_people(
    person: np.ndarray,
    pose_probs: list[np.ndarray],
    threshold: float,
    max_assign_px: float,
    scale: float = 0.25,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Split the combined person mask into one mask per pose.

    The selfie mask has the tight outline but can't tell people apart; pose masks can, but
    their edges are rough. So each selfie pixel goes to the nearest pose mask, and each
    person also keeps their own pose mask in case the selfie model missed them.
    Returns (one mask per pose, selfie pixels too far from every pose to assign).
    """
    if not pose_probs:
        return [], person
    h, w = person.shape
    sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
    hard = [p > threshold for p in pose_probs]
    # distances at reduced scale; ownership only needs to be roughly right near the edges
    dists = np.stack([_distance_small(m, (sw, sh)) for m in hard])
    owner = np.argmin(dists, axis=0).astype(np.int16)
    owner[dists.min(axis=0) > max_assign_px * scale] = -1
    owner = cv2.resize(owner, (w, h), interpolation=cv2.INTER_NEAREST)
    masks = [(person & (owner == i)) | hard[i] for i in range(len(hard))]
    return masks, person & (owner == -1)


def _distance_small(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    small = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    return cv2.distanceTransform(1 - small, cv2.DIST_L2, cv2.DIST_MASK_5)
