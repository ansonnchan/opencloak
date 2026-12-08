import numpy as np

from opencloak.core.config import Config
from opencloak.core.engine import Engine

H, W = 60, 80
CFG = Config(
    learn_after_frames=1, mask_grow_px=0, mask_feather_px=0, learn_margin_px=0, transition_s=0.3
)
WALL = np.full((H, W, 3), 50, np.uint8)


def scene_with_person() -> tuple[np.ndarray, np.ndarray]:
    frame = WALL.copy()
    frame[20:40, 30:50] = 230  # the "person"
    prob = np.zeros((H, W), np.float32)
    prob[20:40, 30:50] = 1.0
    return frame, prob


def warm_up(engine: Engine) -> float:
    """Learn the empty wall first, as if the person walked in afterwards."""
    engine.step(WALL, np.zeros((H, W), np.float32), now=0.0)
    return 0.0


def test_visible_by_default():
    e = Engine((H, W), CFG)
    warm_up(e)
    frame, prob = scene_with_person()
    out = e.step(frame, prob, now=0.1).frame
    assert (out == frame).all()


def test_toggle_hides_the_person_after_the_fade():
    e = Engine((H, W), CFG)
    warm_up(e)
    frame, prob = scene_with_person()
    e.toggle()
    e.step(frame, prob, now=0.1)
    out = e.step(frame, prob, now=0.5).frame
    assert (out[20:40, 30:50] == 50).all()
    assert (out[:20] == 50).all()


def test_fade_is_partway_mid_transition():
    e = Engine((H, W), CFG)
    warm_up(e)
    frame, prob = scene_with_person()
    e.step(frame, prob, now=0.1)
    e.toggle()
    out = e.step(frame, prob, now=0.25).frame
    assert 50 < out[30, 40, 0] < 230


def test_toggle_back_reappears():
    e = Engine((H, W), CFG)
    warm_up(e)
    frame, prob = scene_with_person()
    e.toggle()
    e.step(frame, prob, now=0.5)
    e.toggle()
    out = e.step(frame, prob, now=1.0).frame
    assert (out == frame).all()


def test_stays_visible_when_nothing_is_learned():
    e = Engine((H, W), CFG)
    frame, prob = scene_with_person()
    prob[:] = 1.0  # person covers everything, background never seen
    e.toggle()
    e.step(frame, prob, now=0.0)
    out = e.step(frame, prob, now=1.0).frame
    assert (out == frame).all()


def test_specks_are_not_treated_as_people():
    e = Engine((H, W), CFG)
    warm_up(e)
    frame = WALL.copy()
    frame[5, 5] = 230
    prob = np.zeros((H, W), np.float32)
    prob[5, 5] = 1.0
    e.toggle()
    out = e.step(frame, prob, now=1.0).frame
    assert out[5, 5, 0] == 230


def test_recent_position_stays_hidden_after_a_fast_move():
    e = Engine((H, W), CFG)
    warm_up(e)
    frame, prob = scene_with_person()
    e.toggle()
    e.step(frame, prob, now=0.5)
    # the mask jumps away a frame before the body does (segmentation lag)
    moved = np.zeros((H, W), np.float32)
    moved[20:40, 0:20] = 1.0
    out = e.step(frame, moved, now=0.55).frame
    assert (out[20:40, 30:50] == 50).all()
