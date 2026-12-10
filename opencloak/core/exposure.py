import cv2
import numpy as np

from opencloak.core.config import DEFAULT, Config


class ExposureTracker:
    """Follows the camera's auto exposure / white balance, so a background learned under one
    setting can be shown under the current one."""

    def __init__(self, shape: tuple[int, int], cfg: Config = DEFAULT):
        self.cfg = cfg
        s = cfg.exposure_scale
        self.size = (max(1, round(shape[1] * s)), max(1, round(shape[0] * s)))
        self.level = np.ones(3, np.float32)
        # per spot (at reduced scale): the exposure level the background there was learned at
        self.stamp = np.ones((self.size[1], self.size[0], 3), np.float32)
        # reference frame to measure against: a whole second of change is big enough to
        # measure exactly; frame-to-frame steps are tiny and their rounding errors pile up
        # (seen live: it estimated +31% for a real +18%, leaving a ghost of the person)
        self._ref: np.ndarray | None = None
        self._ref_person: np.ndarray | None = None
        self._ref_level = self.level.copy()
        self._since_ref = 0

    def measure(self, frame: np.ndarray, person: np.ndarray) -> bool:
        """Follows the camera's level from this frame. person: who might be in it. False when
        too little of the room was usable to tell (clipped white walls, people covering it)."""
        # shrink as float so averaging keeps fractions of a level
        small = cv2.resize(frame.astype(np.float32), self.size, interpolation=cv2.INTER_AREA)
        # any cell a person touches is out; their dark clothes are what makes the camera adjust
        p = cv2.resize(person.view(np.uint8) * 255, self.size, interpolation=cv2.INTER_AREA) > 0
        if self._ref is None:
            self._rekey(small, p)
            return True
        # same static pixels against the reference: their ratio is the camera's own change
        ok = ~p & ~self._ref_person
        ok &= (small > 8).all(2) & (small < 247).all(2)
        ok &= (self._ref > 8).all(2) & (self._ref < 247).all(2)
        tracked = bool(ok.mean() >= self.cfg.exposure_min_static)
        if tracked:
            ratio = np.median(small[ok] / self._ref[ok], axis=0)
            self.level = (self._ref_level * ratio).astype(np.float32)
        self._since_ref += 1
        if self._since_ref >= self.cfg.exposure_rekey_frames:
            self._rekey(small, p)
        return tracked

    def record(self, new: np.ndarray, old: np.ndarray, alpha: float) -> None:
        """new/old: background pixels learned this frame, first time / again, old ones at the
        background's own rate alpha."""
        n = cv2.resize(new.view(np.uint8), self.size, interpolation=cv2.INTER_NEAREST)
        o = cv2.resize(old.view(np.uint8), self.size, interpolation=cv2.INTER_NEAREST)
        level = np.empty_like(self.stamp)
        level[:] = self.level
        np.copyto(self.stamp, level, where=n[..., None] > 0)
        # learned pixels average in the current level as fast as the background does
        cv2.accumulateWeighted(level, self.stamp, alpha, mask=o)

    def _rekey(self, small: np.ndarray, person: np.ndarray) -> None:
        self._ref, self._ref_person = small, person
        self._ref_level = self.level.copy()
        self._since_ref = 0

    def gain(self, shape: tuple[int, int]) -> np.ndarray:
        """HxWx3 multiplier that brings the stored (exposure-normalised) room to the current
        exposure."""
        m = self.cfg.exposure_max_change
        r = self.level / self.stamp
        # exactly the current level wherever the change since learning is within the cap; the
        # coarse stamps only hold back a bad estimate, so they don't show as blocks
        cap = np.clip(r, 1 - m, 1 + m) / r
        g = cv2.resize(cap.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
        return g * self.level

    def to_today(self, room: np.ndarray) -> np.ndarray:
        """The stored (exposure-normalised) HxWx3 float room at the current exposure."""
        m = self.cfg.exposure_max_change
        r = self.level / self.stamp
        if ((r >= 1 - m) & (r <= 1 + m)).all():
            # the usual case: one number per channel, no full-size gain map (~6 ms at 720p)
            return cv2.multiply(room, (*self.level.tolist(), 0.0))
        return cv2.multiply(room, self.gain(room.shape[:2]))
