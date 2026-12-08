import math
from enum import StrEnum

from opencloak.core.config import DEFAULT, Config


class Phase(StrEnum):
    WAITING = "waiting"  # someone is in view or something is moving
    COUNTDOWN = "countdown"  # empty and still; capturing
    DONE = "done"


class StartCapture:
    """Waits for an empty, still room, then keeps it that way for a few seconds so the real
    background is seen instead of guessed."""

    def __init__(self, now: float, cfg: Config = DEFAULT):
        self.cfg = cfg
        self.restart(now)

    def restart(self, now: float) -> None:
        self.phase = Phase.WAITING
        self.empty_since: float | None = None
        self.done_at: float | None = None
        self.seconds_left = math.ceil(self.cfg.capture_countdown_s)

    def skip(self, now: float) -> None:
        if self.done_at is None:
            self.done_at = now
        self.phase = Phase.DONE

    def update(self, now: float, empty: bool) -> Phase:
        """empty: nobody in view and nothing moving this frame."""
        if self.phase is Phase.DONE:
            return self.phase
        if not empty:
            # anyone walking back in starts the count over
            self.phase = Phase.WAITING
            self.empty_since = None
            self.seconds_left = math.ceil(self.cfg.capture_countdown_s)
            return self.phase
        if self.empty_since is None:
            self.empty_since = now
        t = now - self.empty_since
        self.seconds_left = max(0, math.ceil(self.cfg.capture_countdown_s - t))
        if t >= self.cfg.capture_countdown_s:
            self.skip(now)
        else:
            self.phase = Phase.COUNTDOWN
        return self.phase

    def just_done(self, now: float) -> bool:
        """True for a short while after capture ends, to tell people to come back."""
        return self.done_at is not None and now - self.done_at < self.cfg.capture_done_s
