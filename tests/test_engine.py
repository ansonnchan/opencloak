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


# --- per-person mode ---

W2 = 120
WALL2 = np.full((H, W2, 3), 50, np.uint8)
CFG2 = Config(
    learn_after_frames=1,
    mask_grow_px=0,
    mask_feather_px=0,
    learn_margin_px=0,
    transition_s=0.3,
    assign_px=5,
)


def two_people(overlap: bool = False):
    """Person 0 on the left, person 1 on the right (optionally standing in front of 0)."""
    frame = WALL2.copy()
    a = np.zeros((H, W2), np.float32)
    b = np.zeros((H, W2), np.float32)
    a[20:50, 10:40] = 1.0
    b[20:50, (30 if overlap else 70) : (60 if overlap else 100)] = 1.0
    frame[a > 0] = 200
    frame[b > 0] = 120
    return frame, np.maximum(a, b), {0: a, 1: b}


def warm_up2(engine: Engine) -> None:
    engine.step(WALL2, np.zeros((H, W2), np.float32), now=0.0, people={})


def test_only_the_toggled_person_vanishes():
    e = Engine((H, W2), CFG2)
    warm_up2(e)
    frame, prob, people = two_people()
    e.toggle(0)
    e.step(frame, prob, 0.1, people)
    res = e.step(frame, prob, 0.5, people)
    assert (res.frame[20:50, 10:40] == 50).all()
    assert (res.frame[20:50, 70:100] == 120).all()
    assert res.invisible_ids == {0}


def test_visible_person_in_front_stays_visible():
    e = Engine((H, W2), CFG2)
    warm_up2(e)
    frame, prob, people = two_people(overlap=True)
    # person 1 stands in front of person 0, covering columns 30-40
    people[0][20:50, 30:40] = 0.0
    e.toggle(0)
    e.step(frame, prob, 0.1, people)
    out = e.step(frame, prob, 0.5, people).frame
    assert (out[20:50, 10:30] == 50).all()
    assert (out[20:50, 30:60] == 120).all()


def test_space_hides_everyone_then_brings_them_back():
    e = Engine((H, W2), CFG2)
    warm_up2(e)
    frame, prob, people = two_people()
    e.toggle_people([0, 1])
    e.step(frame, prob, 0.1, people)
    out = e.step(frame, prob, 0.5, people).frame
    assert (out == 50).all()
    e.toggle_people([0, 1])
    out = e.step(frame, prob, 1.0, people).frame
    assert (out == frame).all()


def test_space_hides_the_rest_if_only_some_are_invisible():
    e = Engine((H, W2), CFG2)
    e.toggle(0)
    e.toggle_people([0, 1])
    assert e.invisible_ids == {0, 1}


def test_unclaimed_body_parts_stay_visible():
    e = Engine((H, W2), CFG2)
    warm_up2(e)
    frame, prob, people = two_people()
    # a blob the selfie model sees but no pose claims (someone the pose model missed)
    prob[5:15, 105:118] = 1.0
    frame[5:15, 105:118] = 90
    e.toggle(0)
    e.step(frame, prob, 0.1, people)
    out = e.step(frame, prob, 0.5, people).frame
    assert (out[5:15, 105:118] == 90).all()


def test_people_gone_for_a_while_are_forgotten():
    e = Engine((H, W2), Config(forget_person_s=1.0))
    frame, prob, people = two_people()
    e.toggle(0)
    e.step(frame, prob, 0.0, people)
    e.step(WALL2, np.zeros((H, W2), np.float32), 2.0, people={})
    assert e.invisible_ids == set()
