import cv2
import numpy as np

from opencloak.core.config import DEFAULT, Config

# motion only needs a rough look; small is fast and averages out sensor noise
_WIDTH = 160


class MotionMeter:
    """Share of the frame that changed since the last frame; catches pets, not just people."""

    def __init__(self, cfg: Config = DEFAULT):
        self.cfg = cfg
        self._prev: np.ndarray | None = None

    def update(self, frame: np.ndarray) -> float:
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (_WIDTH, max(1, h * _WIDTH // w)), interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        prev, self._prev = self._prev, gray
        if prev is None or prev.shape != gray.shape:
            return 0.0
        moving = cv2.absdiff(gray, prev) > self.cfg.motion_level
        return cv2.countNonZero(moving.view(np.uint8)) / moving.size

    def moving(self, frame: np.ndarray) -> bool:
        return self.update(frame) > self.cfg.motion_frac
