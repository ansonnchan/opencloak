import numpy as np

from opencloak.core.body import (
    L_HAND,
    L_SHOULDER,
    L_THUMB,
    L_WRIST,
    R_HAND,
    R_SHOULDER,
    R_WRIST,
    Body,
)
from opencloak.core.clap import ClapDetector, ClapMode
from opencloak.core.tracking import PersonTracker

FPS = 30


class Det:
    """Clap detector fed by a person tracker, as the app does."""

    def __init__(self, mode: ClapMode = ClapMode.SINGLE):
        self.clap = ClapDetector(mode)
        self.tracker = PersonTracker()

    def update(self, now, bodies):
        return self.clap.update(now, bodies, self.tracker.update(now, bodies))

    @property
    def last_rejected(self):
        return self.clap.last_rejected


SW = 200.0  # shoulder width in pixels


def body(x: float, gap: float, vis: float = 1.0, dy: float = 0.0) -> Body:
    """A person centred at x, palms `gap` shoulder widths apart sideways (negative = crossed
    over) and `dy` apart vertically."""
    p = np.zeros((33, 2))
    p[L_SHOULDER] = (x - SW / 2, 300)
    p[R_SHOULDER] = (x + SW / 2, 300)
    left = np.array([x - gap * SW / 2, 500 - dy * SW / 2])
    right = np.array([x + gap * SW / 2, 500 + dy * SW / 2])
    for i in L_HAND:
        p[i] = left
    for i in R_HAND:
        p[i] = right
    v = np.full(33, vis)
    return Body(p, v)


def run(det: ClapDetector, gaps_per_frame: list[list[float]], xs=(640,), t0: float = 0.0):
    claps = []
    for i, gaps in enumerate(gaps_per_frame):
        bodies = [body(x, g) for x, g in zip(xs, gaps, strict=True)]
        claps += det.update(t0 + i / FPS, bodies)
    return claps


def clap() -> list[list[float]]:
    # hands apart, then together within 3 frames (~0.1 s), then apart again
    return [[1.5]] * 10 + [[1.0], [0.5], [0.1]] + [[0.1]] * 3 + [[1.2]] * 10


def test_palm_gap_ignores_distance_from_camera():
    near = body(640, 0.8)
    far = Body(near.points * 0.5, near.visibility)
    assert abs(near.hand_gap() - far.hand_gap()) < 1e-6


def test_a_clap_toggles():
    claps = run(Det(), clap())
    assert len(claps) == 1
    assert claps[0].person_id == 0


def test_slowly_joining_hands_is_not_a_clap():
    det = Det()
    gaps = [[g] for g in np.linspace(1.5, 0.1, 45)]  # 1.5 s to close
    assert run(det, gaps) == []
    assert det.last_rejected is not None and "slowly" in det.last_rejected


def test_rubbing_hands_is_not_a_clap():
    gaps = [[0.1 + 0.05 * (i % 3)] for i in range(60)]
    assert run(Det(), gaps) == []


def test_raising_one_hand_is_not_a_clap():
    # one hand goes up and away: the gap only grows
    gaps = [[0.8 + i * 0.05] for i in range(30)]
    assert run(Det(), gaps) == []


def test_holding_hands_together_after_a_clap_toggles_once():
    frames = [[1.5]] * 10 + [[1.0], [0.5], [0.1]] + [[0.1]] * 60
    assert len(run(Det(), frames)) == 1


def test_two_claps_far_apart_toggle_twice():
    frames = clap() + [[1.5]] * 30 + clap()
    assert len(run(Det(), frames)) == 2


def test_cooldown_stops_a_quick_second_clap():
    frames = clap()[:16] + [[1.5]] * 2 + [[1.0], [0.5], [0.1]] + [[1.2]] * 5
    assert len(run(Det(), frames)) == 1


def test_double_mode_needs_two_quick_claps():
    one = [[1.5]] * 5 + [[0.8], [0.1]] + [[1.2]] * 4
    assert run(Det(ClapMode.DOUBLE), [[1.5]] * 5 + one + [[1.5]] * 40) == []
    assert len(run(Det(ClapMode.DOUBLE), [[1.5]] * 5 + one + one + [[1.5]] * 5)) == 1


def test_off_mode_never_toggles():
    assert run(Det(ClapMode.OFF), clap()) == []


def test_unsure_shoulders_are_ignored():
    det = Det()
    claps = []
    for i, g in enumerate(clap()):
        claps += det.update(i / FPS, [body(640, g[0], vis=0.2)])
    assert claps == [] and det.clap.people == {}
    # still tracked, so an invisible person who turns sideways keeps their id
    assert list(det.tracker.tracks) == [0]


def test_hands_the_model_is_guessing_at_are_ignored():
    # hands off-screen or hidden still get landmarks; their jitter mustn't read as a clap
    det = Det()
    claps = []
    for i, g in enumerate(clap()):
        b = body(640, g[0])
        b.visibility[[L_WRIST, R_WRIST]] = 0.2
        claps += det.update(i / FPS, [b])
    assert claps == []


def test_only_the_person_who_clapped_is_reported():
    still = [[1.5]] * len(clap())
    frames = [[a[0], b[0]] for a, b in zip(still, clap(), strict=True)]
    claps = run(Det(), frames, xs=(300, 1000))
    assert [c.person_id for c in claps] == [1]


def test_two_people_clapping_together_both_count():
    frames = [[a[0], a[0]] for a in clap()]
    claps = run(Det(), frames, xs=(300, 1000))
    assert sorted(c.person_id for c in claps) == [0, 1]


def test_a_small_natural_clap_counts():
    # starts under a shoulder width apart; landmark jitter reads touching hands as ~0.1
    frames = [[0.9]] * 10 + [[0.5], [0.1]] + [[0.1]] * 2 + [[0.8]] * 10
    assert len(run(Det(), frames)) == 1


def test_hands_that_stop_short_of_touching_are_not_a_clap():
    # fast and from far apart, but the hands never actually meet
    frames = [[1.2]] * 10 + [[0.8], [0.4]] + [[0.35]] * 4 + [[1.0]] * 10
    assert run(Det(), frames) == []


def test_fidgeting_near_each_other_is_not_a_clap():
    # hands wobble between 0.3 and 0.6 quickly: fast, but never a big drop
    gaps = [[0.3 if i % 2 else 0.6] for i in range(60)]
    assert run(Det(), gaps) == []


def test_a_clap_seen_in_only_two_frames_counts():
    # camera at 15 fps in dim light: apart, then together, nothing in between
    det = Det()
    claps = []
    for i, g in enumerate([1.0] * 5 + [0.1] * 3 + [1.0] * 5):
        claps += det.update(i / 15, [body(640, g)])
    assert len(claps) == 1


def test_crossing_arms_is_not_a_clap():
    # palms close fast, pass each other, and end up on the opposite sides
    frames = [[1.5]] * 10 + [[1.0], [0.5], [0.1], [-0.1], [-0.5], [-0.9]] + [[-1.0]] * 10
    det = Det()
    assert run(det, frames) == []
    assert "crossed" in det.last_rejected


def test_crossing_already_past_on_the_meeting_frame_is_not_a_clap():
    # at 15 fps the hands can jump straight from apart to crossed
    det = Det()
    claps = []
    for i, g in enumerate([1.0] * 5 + [-0.3] * 5):
        claps += det.update(i / 15, [body(640, g)])
    assert claps == []


def test_palms_meeting_at_different_heights_is_not_a_clap():
    # forearms stacked one above the other
    det = Det()
    claps = []
    for i, (g, dy) in enumerate([(1.5, 0.0)] * 10 + [(0.0, 0.43)] * 10):
        b = body(640, g, dy=dy)
        if dy:
            # one hand's fingertips rest on the other wrist, so the hands do touch
            b.points[L_THUMB] = b.points[R_WRIST]
        claps += det.update(i / FPS, [b])
    assert claps == []
    assert "heights" in det.last_rejected


def test_a_clap_with_slight_landmark_jitter_past_contact_counts():
    # palms read as slightly overlapping after contact; within the crossing margin
    frames = [[1.5]] * 10 + [[1.0], [0.4], [-0.1], [-0.05], [0.0], [0.1]] + [[1.2]] * 10
    assert len(run(Det(), frames)) == 1


def test_clap_is_reported_shortly_after_contact():
    det = Det()
    times = []
    for i, g in enumerate(clap()):
        if det.update(i / FPS, [body(640, g[0])]):
            times.append(i / FPS)
    contact = 12 / FPS
    assert len(times) == 1 and 0.1 <= times[0] - contact <= 0.2
