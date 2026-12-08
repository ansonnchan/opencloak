from dataclasses import dataclass

import numpy as np

from opencloak.core.body import Body


@dataclass
class Track:
    id: int
    anchor: np.ndarray  # shoulder midpoint
    width: float  # shoulder width
    last_seen: float


class PersonTracker:
    """Gives each person a stable id across frames, matched by where their shoulders are."""

    def __init__(self, timeout_s: float = 1.0):
        # keep an id through brief dropouts (turning sideways, an arm across the face) so an
        # invisible person doesn't pop back into view
        self.timeout_s = timeout_s
        self.tracks: dict[int, Track] = {}
        self._next_id = 0

    def update(self, now: float, bodies: list[Body]) -> list[int]:
        """Returns one id per body, in the order given."""
        free = dict(self.tracks)
        ids = []
        for body in bodies:
            track = self._nearest(free, body)
            if track is None:
                track = Track(self._next_id, body.shoulder_mid, body.shoulder_width, now)
                self.tracks[track.id] = track
                self._next_id += 1
            else:
                del free[track.id]
            track.anchor, track.width, track.last_seen = (
                body.shoulder_mid,
                body.shoulder_width,
                now,
            )
            ids.append(track.id)
        for tid, t in list(self.tracks.items()):
            if now - t.last_seen > self.timeout_s:
                del self.tracks[tid]
        return ids

    @staticmethod
    def _nearest(tracks: dict[int, Track], body: Body) -> Track | None:
        best, best_d = None, float("inf")
        for t in tracks.values():
            d = float(np.linalg.norm(t.anchor - body.shoulder_mid))
            # shoulders don't jump more than a shoulder width between frames
            if d < max(t.width, body.shoulder_width) and d < best_d:
                best, best_d = t, d
        return best
