from dataclasses import dataclass

import numpy as np

from opencloak.core.background import BackgroundModel
from opencloak.core.compositor import blend, distance_to, grow, soft_alpha
from opencloak.core.config import DEFAULT, Config
from opencloak.core.mask import MaskHistory, drop_small_blobs


@dataclass
class StepResult:
    frame: np.ndarray
    coverage: float
    invisible: bool
    # debug views
    alpha: np.ndarray | None
    seen: np.ndarray


class Engine:
    """Frames and person masks in, the invisibility effect out. No devices or UI here."""

    def __init__(self, shape: tuple[int, int], cfg: Config = DEFAULT):
        self.cfg = cfg
        self.background = BackgroundModel(shape, cfg)
        self._history = MaskHistory(cfg.mask_history)
        self.invisible = False
        # 0 = fully visible, 1 = fully gone; eased so vanishing fades instead of popping
        self._progress = 0.0
        self._last_t: float | None = None

    def toggle(self) -> None:
        self.invisible = not self.invisible

    def reset_background(self) -> None:
        self.background.reset()
        self._history.clear()

    def step(self, frame: np.ndarray, person_prob: np.ndarray, now: float) -> StepResult:
        """frame: HxWx3 uint8. person_prob: HxW float in [0, 1]. now: seconds."""
        cfg = self.cfg
        person = drop_small_blobs(person_prob > cfg.mask_threshold, cfg.min_blob_frac)
        dist = distance_to(self._history.push(person))

        self.background.update(frame, grow(dist, cfg.mask_grow_px + cfg.learn_margin_px))
        self._advance(now)

        out, alpha = frame, None
        # nothing learned yet means nothing to show through; stay visible
        if self._progress > 0 and self.background.coverage > 0:
            alpha = soft_alpha(dist, cfg.mask_grow_px, cfg.mask_feather_px) * self._progress
            out = blend(frame, self.background.plate(), alpha)

        return StepResult(
            out, self.background.coverage, self.invisible, alpha, self.background.seen
        )

    def _advance(self, now: float) -> None:
        dt = 0.0 if self._last_t is None else now - self._last_t
        self._last_t = now
        target = 1.0 if self.invisible else 0.0
        rate = dt / self.cfg.transition_s if self.cfg.transition_s > 0 else 1.0
        if self._progress < target:
            self._progress = min(target, self._progress + rate)
        else:
            self._progress = max(target, self._progress - rate)
