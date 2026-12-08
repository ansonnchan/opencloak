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


class Grain:
    """Unit sensor-like noise, made once; each frame takes a random crop of it."""

    SLACK = 64

    def __init__(self, shape: tuple[int, int], seed: int = 0):
        h, w = shape[0] + self.SLACK, shape[1] + self.SLACK
        rng = np.random.default_rng(seed)
        # mostly shared across channels, like a webcam's (its denoiser kills most colour noise)
        luma = rng.standard_normal((h, w, 1), np.float32)
        chroma = rng.standard_normal((h, w, 3), np.float32)
        n = np.sqrt(0.7) * luma + np.sqrt(0.3) * chroma
        # demosaicing blurs real noise a little; blur, then back to unit std dev
        n = cv2.GaussianBlur(n, (3, 3), 0.7)
        self._bank = (n / n.std()).astype(np.float32)
        self._rng = rng

    def apply(self, img: np.ndarray, sigma: float, where: np.ndarray) -> np.ndarray:
        """img with noise of std dev sigma added inside the bounding box of where (HxW bool)."""
        if sigma <= 0:
            return img
        x, y, w, h = cv2.boundingRect(where.view(np.uint8))
        if w == 0:
            return img
        ox, oy = self._rng.integers(0, self.SLACK, 2)
        noise = self._bank[oy + y : oy + y + h, ox + x : ox + x + w]
        out = img.copy()
        roi = img[y : y + h, x : x + w].astype(np.float32)
        out[y : y + h, x : x + w] = cv2.convertScaleAbs(cv2.scaleAdd(noise, sigma, roi))
        return out


def shimmer(
    img: np.ndarray, weight: np.ndarray, strength: float, t: float, amp_px: float
) -> np.ndarray:
    """Heat-haze ripple where weight > 0, so vanishing reads as an effect, not a crossfade.
    weight: HxW float 0-1. strength: 0-1 over the transition."""
    if strength <= 0 or amp_px <= 0:
        return img
    x, y, w, h = cv2.boundingRect((weight > 0).view(np.uint8))
    if w == 0:
        return img
    # a few pixels of slack so the ripple can pull in pixels from just outside the mask
    pad = int(np.ceil(amp_px)) + 1
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    # two waves rising at different speeds; the slight slant keeps it from looking like stripes
    wave = np.sin(ys * 0.16 + xs * 0.03 - t * 14) + 0.5 * np.sin(ys * 0.37 - xs * 0.05 - t * 23)
    dx = wave * (amp_px * strength / 1.5) * weight[y0:y1, x0:x1]
    out = img.copy()
    # remap reads from the whole image, so the crop's map stays in full-image coordinates
    out[y0:y1, x0:x1] = cv2.remap(img, xs + dx, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return out
