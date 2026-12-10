import cv2
import numpy as np

from opencloak.core.config import DEFAULT, Config
from opencloak.core.exposure import ExposureTracker
from opencloak.core.mask import ShadowRule, shadow_like


class BackgroundModel:
    """Learns the empty scene from pixels nobody is standing on."""

    def __init__(self, shape: tuple[int, int], cfg: Config = DEFAULT):
        self.cfg = cfg
        self.h, self.w = shape
        self.match_exposure = cfg.exposure_match
        self.reset()

    def reset(self) -> None:
        self._bg = np.zeros((self.h, self.w, 3), np.float32)
        self._seen = np.zeros((self.h, self.w), np.uint8)
        self._clear_streak = np.zeros((self.h, self.w), np.uint8)
        self._prev_frame: np.ndarray | None = None
        self._fill: np.ndarray | None = None
        self._frames_since_fill = 0
        self._exposure = ExposureTracker((self.h, self.w), self.cfg)
        # did this frame's exposure measurement work? (debug, and gates learning)
        self.exposure_tracked = True
        # live sensor noise (std dev, 0-255), for grain matching
        self.noise = 0.0
        self._frames_since_noise = 0

    @property
    def coverage(self) -> float:
        return cv2.countNonZero(self._seen) / (self.h * self.w)

    @property
    def seen(self) -> np.ndarray:
        return self._seen.astype(bool)

    def update(
        self,
        frame: np.ndarray,
        person: np.ndarray,
        near: np.ndarray | None = None,
        shadow: ShadowRule | None = None,
        keep_out: np.ndarray | None = None,
        dt: float | None = None,
    ) -> None:
        """frame: HxWx3 uint8. person: HxW bool, True where someone might be.
        near/shadow: don't learn shadow-like darkening where near (HxW bool) is set.
        keep_out: HxW bool, also not learned, but still used to measure the exposure.
        dt: seconds per frame; the learning settings are per frame at 30 fps and get scaled."""
        need, alpha = self.cfg.learn_after_frames, self.cfg.bg_alpha
        if dt:
            # at 15 fps a pixel must stay clear as long as at 30, not as many frames, and the
            # room should follow the light as fast
            k = dt * 30
            need = max(1, round(need / k))
            alpha = 1 - (1 - alpha) ** k
        self.exposure_tracked = self._exposure.measure(frame, person)
        clear = ~person
        if keep_out is not None:
            clear &= ~keep_out
        if near is not None and shadow is not None:
            clear &= ~self._shadows(frame, near, shadow)
        if self._prev_frame is not None:
            # only learn what's holding still: a blurred hand the segmenter missed, or a pet,
            # would otherwise smear into the room; a bag that really moved is still, so it's learned
            b, g, r = cv2.split(cv2.absdiff(frame, self._prev_frame))
            clear &= cv2.max(cv2.max(b, g), r) <= self.cfg.motion_level
        prev, self._prev_frame = self._prev_frame, frame.copy()
        # saturating add, then zero where not clear (cv2: ~5x faster than numpy at 720p)
        self._clear_streak = cv2.multiply(cv2.add(self._clear_streak, 1), clear.view(np.uint8))
        learn = self._clear_streak >= need
        if self.match_exposure and not self.exposure_tracked and self._seen.any():
            # a white wall clips as the camera brightens, and its level can't be told; what's
            # learned now would carry the wrong level and show later as a lighter silhouette
            learn[:] = False

        new = learn & (self._seen == 0)
        old = (learn & (self._seen > 0)).astype(np.uint8)

        # stored as if at the start-up exposure: each pixel carries its own exposure exactly,
        # so the room can be shown at today's without patches learned at different times
        level = self._exposure.level
        room = cv2.multiply(frame, (*(1 / level).tolist(), 0.0), dtype=cv2.CV_32F)
        # first sighting: take the pixel as-is, an EMA from zero would start out dark
        np.copyto(self._bg, room, where=new[..., None])
        cv2.accumulateWeighted(room, self._bg, alpha, mask=old)
        self._exposure.record(new, old.view(bool), alpha)
        self._frames_since_noise += 1
        if self._frames_since_noise >= self.cfg.grain_every_frames:
            self._measure_noise(frame, prev, old)
            self._frames_since_noise = 0
        self._seen[new] = 1
        self._frames_since_fill += 1

    def _measure_noise(
        self, frame: np.ndarray, prev: np.ndarray | None, learned: np.ndarray
    ) -> None:
        if prev is None:
            return
        # every 8th pixel, unscaled: shrinking would average the noise away
        ok = learned[::8, ::8] > 0
        if ok.sum() < 50:
            return
        # against the last frame, not the learned room: any mismatch with the room (exposure,
        # local tone mapping) counted as noise there, and live it read 2-10 for a real ~1.5
        d = (frame[::8, ::8].astype(np.float32) - prev[::8, ::8])[ok]
        # MAD, not std: edges and leftover motion are outliers, the noise is the bulk
        d -= np.median(d, axis=0)
        # the difference of two noisy frames has sqrt(2) x the noise of one
        sigma = float(1.4826 * np.median(np.abs(d)) / np.sqrt(2))
        self.noise = sigma if self.noise == 0 else 0.7 * self.noise + 0.3 * sigma

    def _shadows(self, frame: np.ndarray, near: np.ndarray, rule: ShadowRule) -> np.ndarray:
        # a quarter scale is plenty for soft shadows, and ~10x cheaper
        size = (max(1, self.w // 4), max(1, self.h // 4))
        f = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        bg = cv2.resize(self._bg, size, interpolation=cv2.INTER_AREA)
        # compare against the room at today's exposure, or a camera-wide dimming reads as shadow
        bg = self._exposure.to_today(bg)
        n = cv2.resize(near.view(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        s = cv2.resize(self._seen, size, interpolation=cv2.INTER_NEAREST) > 0
        small = (shadow_like(f, bg, rule) & n & s).view(np.uint8)
        return cv2.resize(small, (self.w, self.h), interpolation=cv2.INTER_NEAREST).view(bool)

    def plate(self) -> np.ndarray:
        """The best guess of the empty scene, with never-seen spots filled in. Off exposure
        match, it's the room at the start-up exposure."""
        room = self._bg
        unseen = self._seen == 0
        if unseen.any():
            if self._fill is None or self._frames_since_fill >= self.cfg.fill_every_frames:
                self._fill = self._smooth_fill()
                self._frames_since_fill = 0
            room = room.copy()
            np.copyto(room, self._fill, where=unseen[..., None])
        if self.match_exposure:
            # the patch behind someone was learned before the camera adjusted to them
            room = self._exposure.to_today(room)
        return cv2.convertScaleAbs(room)

    def _smooth_fill(self) -> np.ndarray:
        s = self.cfg.fill_scale
        size = (max(1, round(self.w * s)), max(1, round(self.h * s)))
        # unseen pixels are 0 in _bg, so it's already colour x weight; shrinking both together
        # averages only known pixels (shrinking the plain image let black bleed in as a dark ring)
        premult = cv2.resize(self._bg, size, interpolation=cv2.INTER_AREA)
        weight = cv2.resize(self._seen.astype(np.float32), size, interpolation=cv2.INTER_AREA)
        filled = push_pull(premult, weight).astype(np.float32)
        return cv2.resize(filled, (self.w, self.h), interpolation=cv2.INTER_LINEAR)


def push_pull(premult: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Fill zero-weight holes with a smooth blend of the known pixels around them."""
    # inpaint drags edge pixels inward in streaks; this fills big holes with a soft gradient
    levels = [(premult, weight)]
    while min(levels[-1][1].shape) > 2:
        p, w = levels[-1]
        levels.append((cv2.pyrDown(p), cv2.pyrDown(w)))

    p, w = levels[-1]
    color = p / np.maximum(w, 1e-6)[..., None]
    for p, w in reversed(levels[:-1]):
        up = cv2.pyrUp(color, dstsize=(w.shape[1], w.shape[0]))
        own = p / np.maximum(w, 1e-6)[..., None]
        # trust a pixel's own colour as much as it was actually seen
        a = np.clip(w, 0, 1)[..., None]
        color = own * a + up * (1 - a)
    return color
