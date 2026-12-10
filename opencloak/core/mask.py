from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from opencloak.core.body import L_ARM, R_ARM, Body
from opencloak.core.hands import Hand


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


def keep_attached(
    prob: np.ndarray, anchor: np.ndarray, threshold: float, min_frac: float
) -> np.ndarray:
    """prob with every blob (over threshold) dropped unless at least min_frac of it is anchor."""
    blobs = (prob > threshold).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(blobs, connectivity=8)
    if n <= 1:
        return prob
    hits = np.bincount(labels[anchor & (labels > 0)], minlength=n)
    keep = hits >= min_frac * stats[:, cv2.CC_STAT_AREA]
    keep[0] = True  # below threshold: leave the soft edges alone
    if keep.all():
        return prob
    return np.where(keep[labels], prob, 0.0).astype(prob.dtype)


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


@dataclass(frozen=True)
class ShadowRule:
    min_drop: float
    max_drop: float
    max_spread: float
    min_level: int


def _channel_min_max(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # cv2 per channel; numpy's min/max over the colour axis is strided and ~5x slower
    a, b, c = cv2.split(img)
    return cv2.min(cv2.min(a, b), c), cv2.max(cv2.max(a, b), c)


def shadow_like(frame: np.ndarray, room: np.ndarray, rule: ShadowRule) -> np.ndarray:
    """Where frame is the room darkened the way a shadow darkens it. Same-size uint8 or float
    images; HxW bool."""
    f = frame.astype(np.float32)
    r = room.astype(np.float32)
    ratio = (f + 1) / (r + 1)
    lo, hi = _channel_min_max(ratio)
    drop = _channel_min_max(r - f)[1]
    return (
        (hi <= 1 - rule.min_drop)
        & (lo >= 1 - rule.max_drop)
        & (hi - lo <= rule.max_spread)
        & (drop >= rule.min_level)
    )


def near_differences(
    frame: np.ndarray,
    plate: np.ndarray,
    person: np.ndarray,
    seen: np.ndarray,
    level: int,
    band_px: float,
    bridge_px: float = 24,
    light_change: float = 0.25,
    scale: float = 0.25,
    shadow: ShadowRule | None = None,
    allow: np.ndarray | None = None,
    block: np.ndarray | None = None,
) -> np.ndarray:
    """Pixels next to a person that clearly differ from the captured room: blurred fast hands,
    stray hair, the mask lagging, their shadow. HxW bool, not including the person mask.
    shadow: also count shadow-like darkening, even under level (a soft shadow on a white wall).
    allow: HxW bool reached beyond the band (around
    fast hands); block: HxW bool never taken (around slow hands, whatever they hold)."""
    h, w = person.shape
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    f = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    b = cv2.resize(plate, size, interpolation=cv2.INTER_AREA)
    # strongest channel, so a colour change counts as much as a brightness change; the median
    # drops sensor-noise specks
    d = cv2.medianBlur(_channel_min_max(cv2.absdiff(f, b))[1], 3)
    # any cell the body touches is body; a half-covered edge cell differs from the room only
    # because of the body in it, and would grow the outline
    p = cv2.resize(person.view(np.uint8) * 255, size, interpolation=cv2.INTER_AREA) > 0
    s = cv2.resize(seen.view(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    # a lighting change (camera exposure, a lamp) scales every channel about equally and not
    # by much; hiding it would stamp a stale patch of room around the person, so it doesn't count
    ratio = (f.astype(np.float32) + 1) / (b.astype(np.float32) + 1)
    lo, hi = _channel_min_max(ratio)
    lighting = (lo >= 1 - light_change) & (hi <= 1 + light_change) & (hi - lo <= 0.1)
    dist = cv2.distanceTransform((~p).view(np.uint8), cv2.DIST_L2, 3)
    near = dist <= band_px * scale
    if allow is not None:
        near |= _shrink(allow, size)
    cand = (d > level) & ~lighting
    if shadow is not None:
        cand |= shadow_like(f, b, shadow)
    # shadow-like too: a wall the camera brightened less than the room's exposure estimate
    # (local tone mapping) also reads as evenly darker, and reaching far hid whole walls
    cand &= near
    # only where the room was actually seen; a guessed fill differs from everything
    cand &= s & ~p
    if block is not None:
        cand &= ~_shrink(block, size)
    if not cand.any():
        return np.zeros((h, w), bool)
    # keep only differences connected to the person, so a pet or someone across the room isn't
    # swallowed just for being nearby; small gaps bridge, since a blurred hand's faint edge can
    # fall under the threshold right where it meets the arm
    k = max(1, round(bridge_px * scale))
    bridged = cv2.dilate(cand.view(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0
    _, labels = cv2.connectedComponents((bridged | p).view(np.uint8), connectivity=8)
    attached = (np.isin(labels, np.unique(labels[p])) & cand).view(np.uint8)
    # one small pixel of slack: at reduced scale, a hand's edge would otherwise be left as a fringe
    attached = cv2.dilate(attached, np.ones((3, 3), np.uint8))
    up = cv2.resize(attached * 255, (w, h), interpolation=cv2.INTER_LINEAR)
    return up > 127


def _shrink(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return cv2.resize(mask.view(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0


def arm_mask(
    bodies: list[Body],
    shape: tuple[int, int],
    width: float,
    hand: float,
    min_visibility: float,
    hands: list[Hand] | None = None,
    slow_hand: float | None = None,
) -> np.ndarray:
    """Thick bands along each arm the pose model is sure about. width and hand (radius) are in
    shoulder widths. hands: palm speeds; a slow hand gets a slow_hand disc and no finger bands.
    HxW bool."""
    # the segmenter drops arms held out wide (it's tuned for head-and-shoulders framing), and a
    # fast arm blurs into a smear; the pose model still knows where the arm is
    out = np.zeros(shape, np.uint8)
    slow = {(id(h.body), h.left) for h in hands or [] if not h.fast and h.body is not None}
    for b in bodies:
        sw = b.shoulder_width
        if sw < 1:
            continue
        thick = max(1, round(width * sw))
        for left, arm in ((True, L_ARM), (False, R_ARM)):
            still = (id(b), left) in slow
            # shoulder -> elbow -> wrist always; the finger bands only while the hand smears
            for a, c in arm[:2] if still else arm:
                if min(b.visibility[a], b.visibility[c]) < min_visibility:
                    continue
                pa = tuple(int(v) for v in np.round(b.points[a]))
                pc = tuple(int(v) for v in np.round(b.points[c]))
                cv2.line(out, pa, pc, 1, thick, cv2.LINE_8)
            idx = [15, 17, 19] if left else [16, 18, 20]
            if b.visibility[idx].min() >= min_visibility:
                centre = tuple(int(v) for v in np.round(b.palm(left)))
                r = slow_hand if still and slow_hand is not None else hand
                cv2.circle(out, centre, max(1, round(r * sw)), 1, -1)
    return out.view(bool)


def body_masks(bodies: list[Body], shape: tuple[int, int], threshold: float) -> np.ndarray:
    """Union of the pose model's own per-person masks. HxW bool."""
    # the selfie segmenter is tuned for head-and-shoulders framing and can drop legs or arms
    # at the sides; held still, those would be learned into the room and never vanish
    out = np.zeros(shape, bool)
    for b in bodies:
        if b.mask is not None and b.mask.shape == shape:
            out |= b.mask > threshold
    return out
