from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from opencloak.core.body import Body
from opencloak.core.config import DEFAULT_CLAP, ClapConfig


class ClapMode(StrEnum):
    SINGLE = "single"
    DOUBLE = "double"  # clap twice; for when single claps misfire
    OFF = "off"  # keyboard only


@dataclass
class Clap:
    t: float
    person_id: int


@dataclass
class _Person:
    id: int
    anchor: np.ndarray  # shoulder midpoint, for matching across frames
    width: float
    last_seen: float
    # (time, gap, side, height diff) for the last second or so; see Body for each
    history: deque = field(default_factory=lambda: deque(maxlen=60))
    # False after a clap until the hands separate again
    armed: bool = True
    last_clap: float = -1e9
    # palms met: (when, which side the left palm was on while apart); confirmed if they don't cross
    pending: tuple[float, float] | None = None

    @property
    def gap(self) -> float:
        return self.history[-1][1] if self.history else float("nan")

    @property
    def side(self) -> float:
        return self.history[-1][2] if self.history else float("nan")

    @property
    def height_diff(self) -> float:
        return self.history[-1][3] if self.history else float("nan")


class ClapDetector:
    """Watches each person's palms: apart, then together fast = a clap."""

    def __init__(self, mode: ClapMode = ClapMode.SINGLE, cfg: ClapConfig = DEFAULT_CLAP):
        self.mode = mode
        self.cfg = cfg
        self.people: dict[int, _Person] = {}
        self._next_id = 0
        self._last_toggle = -1e9
        # ids of this frame's bodies, in the order they were passed in
        self.body_ids: list[int | None] = []
        # for tuning: why the last near-clap didn't count
        self.last_rejected: str | None = None

    def update(self, now: float, bodies: list[Body]) -> list[Clap]:
        self.body_ids = []
        claps: list[Clap] = []
        free = dict(self.people)
        for body in bodies:
            if not body.shoulders_visible(self.cfg.min_visibility):
                self.body_ids.append(None)
                continue
            person = self._match(free, body)
            if person is None:
                person = _Person(self._next_id, body.shoulder_mid, body.shoulder_width, now)
                self.people[person.id] = person
                self._next_id += 1
            else:
                del free[person.id]
            person.anchor, person.width, person.last_seen = (
                body.shoulder_mid,
                body.shoulder_width,
                now,
            )
            person.history.append((now, body.hand_gap(), body.hand_side(), body.hand_height_diff()))
            self.body_ids.append(person.id)
            if self._clapped(person, now):
                claps.append(Clap(now, person.id))

        for pid, p in list(self.people.items()):
            if now - p.last_seen > self.cfg.person_timeout_s:
                del self.people[pid]

        if self.mode == ClapMode.OFF:
            return []
        if self.mode == ClapMode.DOUBLE:
            claps = self._doubles(claps)
        return self._cooled(claps)

    def _clapped(self, p: _Person, now: float) -> bool:
        if p.pending is None and self._met_fast(p, now):
            if not self._same_height(p) or self._crossed(p):
                return False
            p.pending = (now, self._side_before_meeting(p, now))
        return p.pending is not None and self._confirm(p, now)

    def _met_fast(self, p: _Person, now: float) -> bool:
        """Palms just met after the gap shrank a lot, quickly."""
        cfg = self.cfg
        gap = p.gap
        if gap >= cfg.rearm:
            p.armed = True
        if not p.armed or gap > cfg.meet_max:
            return False

        # how wide they started doesn't matter: natural claps start anywhere from half to a
        # full shoulder width apart
        p.armed = False
        recent = [(t, g) for t, g, *_ in p.history if now - t <= cfg.lookback_s]
        # latest widest point: hands often pause before a clap; timing from the pause's start
        # would make a fast clap look slow
        t_wide, g_wide = max(reversed(recent), key=lambda s: s[1])
        drop = g_wide - gap
        if drop < cfg.min_drop:
            if any(g >= gap + cfg.min_drop for _, g, *_ in p.history):
                self.last_rejected = "hands met slowly"
            # otherwise never apart: rubbing hands, steepling fingers
            return False
        speed = drop / max(now - t_wide, 1e-6)
        if speed < cfg.min_speed:
            self.last_rejected = f"hands met slowly ({speed:.1f}/s)"
            return False
        return True

    def _same_height(self, p: _Person) -> bool:
        if p.height_diff > self.cfg.max_height_diff:
            self.last_rejected = f"palms at different heights ({p.height_diff:.2f})"
            return False
        return True

    def _side_before_meeting(self, p: _Person, now: float) -> float:
        # sign of the side offset back when the hands were widest apart (reliable, not noise)
        recent = [(t, g, s) for t, g, s, _ in p.history if now - t <= self.cfg.lookback_s]
        _, _, side = max(reversed(recent), key=lambda r: r[1])
        return 1.0 if side >= 0 else -1.0

    def _crossed(self, p: _Person, before: float | None = None) -> bool:
        """Have the palms passed each other? (crossing arms, not clapping)"""
        if before is None:
            before = self._side_before_meeting(p, p.history[-1][0])
        # at 15 fps the hands can already be past each other on the frame they "meet"
        if p.side * before < -self.cfg.cross_margin:
            self.last_rejected = "hands crossed (arms crossing, not a clap)"
            p.pending = None
            return True
        return False

    def _confirm(self, p: _Person, now: float) -> bool:
        t_meet, before = p.pending
        if self._crossed(p, before):
            return False
        if now - t_meet >= self.cfg.confirm_s:
            p.pending = None
            return True
        return False

    def _doubles(self, claps: list[Clap]) -> list[Clap]:
        out = []
        for c in claps:
            p = self.people.get(c.person_id)
            if p is None:
                continue
            if c.t - p.last_clap <= self.cfg.double_window_s:
                out.append(c)
                p.last_clap = -1e9
            else:
                p.last_clap = c.t
        return out

    def _cooled(self, claps: list[Clap]) -> list[Clap]:
        out = []
        for c in claps:
            if c.t - self._last_toggle >= self.cfg.cooldown_s:
                out.append(c)
                self._last_toggle = c.t
        return out

    @staticmethod
    def _match(people: dict[int, _Person], body: Body) -> _Person | None:
        best, best_d = None, float("inf")
        for p in people.values():
            d = float(np.linalg.norm(p.anchor - body.shoulder_mid))
            # shoulders don't jump more than a shoulder width between frames
            if d < max(p.width, body.shoulder_width) and d < best_d:
                best, best_d = p, d
        return best
