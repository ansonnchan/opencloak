import numpy as np

from opencloak.core.capture import Phase, StartCapture
from opencloak.core.config import Config
from opencloak.core.motion import MotionMeter

CFG = Config(capture_countdown_s=3.0, capture_done_s=2.0)


def test_waits_while_someone_is_in_view():
    c = StartCapture(0.0, CFG)
    for t in range(10):
        assert c.update(float(t), empty=False) is Phase.WAITING


def test_counts_down_once_the_room_is_empty():
    c = StartCapture(0.0, CFG)
    c.update(0.0, empty=False)
    assert c.update(5.0, empty=True) is Phase.COUNTDOWN
    assert c.seconds_left == 3
    c.update(6.5, empty=True)
    assert c.seconds_left == 2
    assert c.update(8.0, empty=True) is Phase.DONE
    assert c.just_done(9.0)
    assert not c.just_done(10.5)


def test_someone_coming_back_restarts_the_count():
    c = StartCapture(0.0, CFG)
    c.update(0.0, empty=True)
    c.update(2.5, empty=True)
    assert c.update(2.6, empty=False) is Phase.WAITING
    assert c.update(2.7, empty=True) is Phase.COUNTDOWN
    assert c.update(5.6, empty=True) is Phase.COUNTDOWN
    assert c.update(5.7, empty=True) is Phase.DONE


def test_skip_and_restart():
    c = StartCapture(0.0, CFG)
    c.skip(1.0)
    assert c.update(1.1, empty=False) is Phase.DONE
    c.restart(10.0)
    assert c.update(10.1, empty=False) is Phase.WAITING
    assert not c.just_done(10.1)


def frame(v: int, box: tuple[int, int] | None = None) -> np.ndarray:
    f = np.full((120, 160, 3), v, np.uint8)
    if box:
        x, y = box
        f[y : y + 20, x : x + 30] = 255
    return f


def test_a_still_scene_is_not_moving_even_with_sensor_noise():
    m = MotionMeter(Config())
    rng = np.random.default_rng(0)
    for _ in range(5):
        noisy = np.clip(frame(100).astype(int) + rng.integers(-6, 7, (120, 160, 3)), 0, 255)
        assert not m.moving(noisy.astype(np.uint8))


def test_something_moving_is_caught():
    # a cat-sized blob walking across: no person detector would flag it
    m = MotionMeter(Config())
    m.moving(frame(60, (10, 50)))
    assert m.moving(frame(60, (40, 50)))
