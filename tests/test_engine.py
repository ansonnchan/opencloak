from dataclasses import replace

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


def test_invisible_person_stays_hidden_when_pose_misses_a_frame():
    e = Engine((H, W2), CFG2)
    warm_up2(e)
    frame, prob, people = two_people()
    e.toggle(0)
    e.step(frame, prob, 0.1, people)
    e.step(frame, prob, 0.5, people)
    # the selfie model still sees person 0, but the pose model lost them this frame
    res = e.step(frame, prob, 0.53, {1: people[1]})
    assert (res.frame[20:50, 10:40] == 50).all()
    assert (res.frame[20:50, 70:100] == 120).all()


def test_a_missed_person_is_only_held_briefly():
    e = Engine((H, W2), replace(CFG2, track_timeout_s=1.0))
    warm_up2(e)
    frame, prob, people = two_people()
    e.toggle(0)
    e.step(frame, prob, 0.1, people)
    e.step(frame, prob, 0.5, people)
    # past the tracker timeout they come back under a new id, so the old one isn't held
    res = e.step(frame, prob, 2.0, {1: people[1]})
    assert (res.frame[20:50, 10:40] == 200).all()


def test_people_gone_for_a_while_are_forgotten():
    e = Engine((H, W2), Config(forget_person_s=1.0))
    frame, prob, people = two_people()
    e.toggle(0)
    e.step(frame, prob, 0.0, people)
    e.step(WALL2, np.zeros((H, W2), np.float32), 2.0, people={})
    assert e.invisible_ids == set()


def hidden_with(extra_box, value=180, room_diff=True, bridge_px=24.0):
    """Person invisible, plus something the segmenter missed drawn at extra_box."""
    # learning frozen after first sight: the app needs 10 clear frames, the test config only 1
    e = Engine((H, W), replace(CFG, bg_alpha=0.0, room_diff_bridge_px=bridge_px))
    e.room_diff = room_diff
    warm_up(e)
    frame, prob = scene_with_person()
    y0, y1, x0, x1 = extra_box
    frame[y0:y1, x0:x1] = value
    e.toggle()
    e.step(frame, prob, now=0.1)
    return e.step(frame, prob, now=0.5).frame


def test_blurred_hand_next_to_the_body_is_hidden_too():
    # a fast hand smears into something the segmenter doesn't call a person
    out = hidden_with((24, 36, 50, 62))
    assert (out[24:36, 50:62] == 50).all()
    assert (out[20:40, 30:50] == 50).all()


def test_differences_not_touching_the_body_stay_visible():
    # a pet across the room is near enough to be in the band but not connected
    # (gap bridging scaled down: 24 px would span a third of this tiny frame)
    out = hidden_with((4, 14, 0, 12), value=200, bridge_px=4)
    assert (out[4:14, 0:12] == 200).all()


def test_room_diff_can_be_turned_off():
    out = hidden_with((24, 36, 50, 62), room_diff=False)
    assert (out[24:36, 50:62] == 180).all()


def test_small_differences_are_ignored():
    # sensor noise or leftover exposure mismatch next to the body stays as it is
    out = hidden_with((24, 36, 50, 62), value=60)
    # (the body mask's own edge reaches a pixel or two in)
    assert (out[24:36, 53:62] == 60).all()


def test_arm_bands_are_hidden_and_never_learned():
    e = Engine((H, W), CFG)
    warm_up(e)
    frame, prob = scene_with_person()
    # an arm held out to the side that the segmenter dropped
    frame[28:32, 50:75] = 200
    arms = np.zeros((H, W), bool)
    arms[26:34, 48:78] = True
    e.toggle()
    for i in range(1, 12):
        out = e.step(frame, prob, now=i * 0.1, arms=arms).frame
    assert (out[28:32, 52:75] == 50).all()
    # held still the whole time, yet the room under it wasn't learned as the arm
    assert (e.background.plate()[28:32, 52:75] == 50).all()


def test_a_dark_sleeve_on_a_bright_wall_still_counts():
    # much darker than the wall, not a lighting shift
    e_out = hidden_with((24, 36, 50, 62), value=10)
    assert (e_out[24:36, 50:62] == 50).all()


def striped_wall_scene():
    wall = WALL.copy()
    wall[:, ::4] = 120  # texture, so a ripple is visible
    e = Engine((H, W), replace(CFG, shimmer_px=6.0))
    e.step(wall, np.zeros((H, W), np.float32), now=0.0)
    frame, prob = wall.copy(), np.zeros((H, W), np.float32)
    frame[20:40, 30:50] = 230
    prob[20:40, 30:50] = 1.0
    return e, wall, frame, prob


def test_shimmer_ripples_mid_fade_and_settles_after():
    e, wall, frame, prob = striped_wall_scene()
    e.toggle()
    e.step(frame, prob, now=0.0)
    mid = e.step(frame, prob, now=0.15).frame
    e.shimmer = False
    e2, *_ = striped_wall_scene()
    e2.shimmer = False
    e2.toggle()
    e2.step(frame, prob, now=0.0)
    plain = e2.step(frame, prob, now=0.15).frame
    assert (mid[20:40, 30:50] != plain[20:40, 30:50]).any()
    # once fully gone, no ripple: just the wall
    e.shimmer = True
    assert (e.step(frame, prob, now=0.5).frame[20:40, 30:50] == wall[20:40, 30:50]).all()


def test_soft_shadow_next_to_an_invisible_person_is_hidden():
    # 20% darker than the wall: a shadow, under the room-diff level of 30
    out = hidden_with((20, 40, 50, 62), value=40)
    assert (out[20:40, 50:62] == 50).all()


def test_shadows_can_be_turned_off():
    e = Engine((H, W), replace(CFG, bg_alpha=0.0, shadows=False))
    warm_up(e)
    frame, prob = scene_with_person()
    frame[20:40, 50:62] = 40
    e.toggle()
    e.step(frame, prob, now=0.1)
    assert (e.step(frame, prob, now=0.5).frame[20:40, 50:62] == 40).all()


def run_noisy_scene(grain: bool) -> np.ndarray:
    rng = np.random.default_rng(2)
    e = Engine((H, W), replace(CFG, bg_alpha=0.05, grain_every_frames=1))
    e.grain = grain

    def noisy(img):
        return (img + rng.normal(0, 4, img.shape)).clip(0, 255).astype(np.uint8)

    for i in range(30):
        e.step(noisy(WALL), np.zeros((H, W), np.float32), now=i * 0.01)
    frame, prob = scene_with_person()
    e.toggle()
    for i in range(10):
        out = e.step(noisy(frame), prob, now=1 + i * 0.1).frame
    return out[22:38, 32:48].astype(float)


def test_the_room_behind_someone_gets_the_live_grain():
    # without grain the learned room is an average, much smoother than the live picture
    assert run_noisy_scene(grain=False).std() < 2
    assert run_noisy_scene(grain=True).std() > 3
