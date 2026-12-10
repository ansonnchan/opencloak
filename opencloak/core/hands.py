from dataclasses import dataclass

import numpy as np

from opencloak.core.body import Body


@dataclass
class Hand:
    """One palm the pose model sees, and whether it's moving fast enough to smear."""

    centre: np.ndarray  # (2,) px
    shoulder_width: float
    fast: bool
    # the body it belongs to and which side; None for a fast hand the pose model just lost
    body: Body | None = None
    left: bool = True


# compared by identity: the default == would compare the numpy centres and raise
@dataclass(eq=False)
class _Seen:
    centre: np.ndarray
    shoulder_width: float
    fast_until: float


class HandMotion:
    """Palm speeds across frames, in shoulder widths per second."""

    def __init__(self, fast_speed: float, hold_s: float, min_visibility: float):
        self.fast_speed = fast_speed
        # stay "fast" a moment after slowing down: the smear trails the hand
        self.hold_s = hold_s
        self.min_visibility = min_visibility
        self._prev: list[_Seen] = []
        self._t: float | None = None

    def update(self, now: float, bodies: list[Body]) -> list[Hand]:
        dt = 0.0 if self._t is None else now - self._t
        self._t = now
        free = list(self._prev)
        hands: list[Hand] = []
        seen: list[_Seen] = []
        for b in bodies:
            sw = b.shoulder_width
            if sw < 1:
                continue
            for left in (True, False):
                idx = [15, 17, 19] if left else [16, 18, 20]
                if b.visibility[idx].min() < self.min_visibility:
                    continue
                centre = b.palm(left)
                fast_until = -np.inf
                prev = _nearest(free, centre, sw)
                if prev is not None:
                    free.remove(prev)
                    fast_until = prev.fast_until
                    speed = float(np.linalg.norm(centre - prev.centre)) / sw / max(dt, 1e-6)
                    if dt > 0 and speed >= self.fast_speed:
                        fast_until = now + self.hold_s
                fast = now < fast_until
                hands.append(Hand(centre, sw, fast, b, left))
                seen.append(_Seen(centre, sw, fast_until))
        # a fast hand blurs, and the pose model can lose it right then; keep its zone briefly
        for p in free:
            if now < p.fast_until:
                hands.append(Hand(p.centre, p.shoulder_width, True))
                seen.append(p)
        self._prev = seen
        return hands


def _nearest(prev: list[_Seen], centre: np.ndarray, sw: float) -> _Seen | None:
    best, best_d = None, float("inf")
    for p in prev:
        d = float(np.linalg.norm(p.centre - centre))
        # a palm doesn't jump a shoulder width in one frame, even at 15 fps
        if d < max(sw, p.shoulder_width) and d < best_d:
            best, best_d = p, d
    return best
