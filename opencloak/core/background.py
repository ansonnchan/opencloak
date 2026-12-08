import cv2
import numpy as np

from opencloak.core.config import DEFAULT, Config


class BackgroundModel:
    """Learns the empty scene from pixels nobody is standing on."""

    def __init__(self, shape: tuple[int, int], cfg: Config = DEFAULT):
        self.cfg = cfg
        self.h, self.w = shape
        self.reset()

    def reset(self) -> None:
        self._bg = np.zeros((self.h, self.w, 3), np.float32)
        self._seen = np.zeros((self.h, self.w), np.uint8)
        self._clear_streak = np.zeros((self.h, self.w), np.uint8)
        self._fill: np.ndarray | None = None
        self._frames_since_fill = 0

    @property
    def coverage(self) -> float:
        return cv2.countNonZero(self._seen) / (self.h * self.w)

    @property
    def seen(self) -> np.ndarray:
        return self._seen.astype(bool)

    def update(self, frame: np.ndarray, person: np.ndarray) -> None:
        """frame: HxWx3 uint8. person: HxW bool, True where someone might be."""
        clear = ~person
        self._clear_streak = np.where(clear, np.minimum(self._clear_streak + 1, 255), 0).astype(
            np.uint8
        )
        learn = self._clear_streak >= self.cfg.learn_after_frames

        new = learn & (self._seen == 0)
        old = (learn & (self._seen > 0)).astype(np.uint8)

        # first sighting: take the pixel as-is, an EMA from zero would start out dark
        np.copyto(self._bg, frame, where=new[..., None])
        cv2.accumulateWeighted(frame, self._bg, self.cfg.bg_alpha, mask=old)
        self._seen[new] = 1
        self._frames_since_fill += 1

    def plate(self) -> np.ndarray:
        """The best guess of the empty scene, with never-seen spots filled in."""
        bg = cv2.convertScaleAbs(self._bg)
        unseen = self._seen == 0
        if not unseen.any():
            return bg
        if self._fill is None or self._frames_since_fill >= self.cfg.fill_every_frames:
            self._fill = self._inpaint(bg, unseen)
            self._frames_since_fill = 0
        np.copyto(bg, self._fill, where=unseen[..., None])
        return bg

    def _inpaint(self, bg: np.ndarray, unseen: np.ndarray) -> np.ndarray:
        s = self.cfg.fill_scale
        small = cv2.resize(bg, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        small_mask = cv2.resize(
            unseen.astype(np.uint8) * 255,
            (small.shape[1], small.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        filled = cv2.inpaint(small, small_mask, self.cfg.fill_radius_px, cv2.INPAINT_TELEA)
        return cv2.resize(filled, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
