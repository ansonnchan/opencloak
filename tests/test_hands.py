from dataclasses import replace

import numpy as np

from opencloak.core.body import Body
from opencloak.core.config import Config
from opencloak.core.engine import Engine
from opencloak.core.hands import Hand, HandMotion
from opencloak.core.mask import arm_mask, near_differences

H, W = 120, 200
WALL = np.full((H, W, 3), 200, np.uint8)
CFG = Config(
    learn_after_frames=1,
    mask_grow_px=0,
    mask_feather_px=0,
    learn_margin_px=0,
    transition_s=0.1,
    bg_alpha=0.0,
    room_diff_band_px=60,
    room_diff_body_px=4,
    room_diff_bridge_px=4,
    shadow_band_px=60,
    room_diff_slow_hand=0.5,
    grain_match=False,
)


def body_at(palm_x: float, sw: float = 40.0) -> Body:
    """Shoulders at y=60, left palm (wrist and knuckles) at (palm_x, 30); right hand hidden."""
    p = np.zeros((33, 2), np.float32)
    p[11], p[12] = (100, 60), (100 + sw, 60)
    p[13] = (palm_x, 45)
    p[15] = p[17] = p[19] = p[21] = (palm_x, 30)
    v = np.ones(33, np.float32)
    v[[16, 18, 20, 22]] = 0.0
    return Body(p, v)


def test_a_palm_counts_as_fast_only_while_it_moves_quickly():
    hm = HandMotion(fast_speed=2.0, hold_s=0.3, min_visibility=0.5)
    assert not hm.update(0.0, [body_at(50)])[0].fast
    # 5 px in 0.1 s with 40 px shoulders: 1.25 shoulder widths / s
    assert not hm.update(0.1, [body_at(55)])[0].fast
    # 20 px in 0.1 s: 5 shoulder widths / s
    assert hm.update(0.2, [body_at(75)])[0].fast
    # stopped, but the smear trails it a moment
    assert hm.update(0.3, [body_at(75)])[0].fast
    assert not hm.update(0.6, [body_at(75)])[0].fast


def test_a_fast_hand_the_pose_model_loses_keeps_its_zone_briefly():
    hm = HandMotion(fast_speed=2.0, hold_s=0.3, min_visibility=0.5)
    hm.update(0.0, [body_at(50)])
    hm.update(0.1, [body_at(75)])
    lost = hm.update(0.2, [])
    assert len(lost) == 1 and lost[0].fast and lost[0].body is None
    assert hm.update(0.5, []) == []


def test_a_slow_hand_gets_a_small_disc_and_no_finger_bands():
    b = body_at(50)
    still = [Hand(b.palm(True), b.shoulder_width, fast=False, body=b, left=True)]
    big = arm_mask([b], (H, W), 0.35, 0.3, 0.5)
    small = arm_mask([b], (H, W), 0.35, 0.3, 0.5, still, slow_hand=0.1)
    # 0.3 x 40 = 12 px around the palm, vs 4 px for a still hand
    assert big[30, 40] and not small[30, 40]
    assert small[30, 50]
    assert small.sum() < big.sum()


def held_object_scene():
    """Invisible person with a raised hand at (50, 30) holding a dark bottle above it."""
    e = Engine((H, W), CFG)
    e.step(WALL, np.zeros((H, W), np.float32), 0.0)
    frame = WALL.copy()
    prob = np.zeros((H, W), np.float32)
    prob[60:120, 90:140] = 1.0  # torso
    prob[28:62, 46:54] = 1.0  # raised arm and hand
    frame[prob > 0] = 90
    frame[5:28, 47:53] = 20  # the bottle, which the segmenter doesn't call a person
    e.toggle()
    return e, frame, prob


def test_something_held_in_a_still_hand_stays_visible():
    e, frame, prob = held_object_scene()
    b = body_at(50)
    hands = [Hand(b.palm(True), 40.0, fast=False, body=b, left=True)]
    for t in (0.1, 0.2, 0.3):
        out = e.step(frame, prob, t, hands=hands).frame
    assert (out[5:20, 47:53] == 20).all()
    # the person is still gone
    assert (out[70:110, 95:135] == 200).all()


def test_a_fast_hand_still_hides_its_smear():
    e, frame, prob = held_object_scene()
    hands = [Hand(np.array([50.0, 30.0]), 40.0, fast=True)]
    for t in (0.1, 0.2, 0.3):
        out = e.step(frame, prob, t, hands=hands).frame
    assert (out[5:28, 47:53] == 200).all()


def test_without_hands_the_room_diff_reaches_the_full_band():
    e, frame, prob = held_object_scene()
    for t in (0.1, 0.2, 0.3):
        out = e.step(frame, prob, t).frame
    assert (out[5:28, 47:53] == 200).all()


def test_room_diff_keeps_to_a_tight_band_away_from_hands():
    plate = WALL.copy()
    person = np.zeros((H, W), bool)
    person[60:120, 90:140] = True
    frame = plate.copy()
    frame[70:90, 140:180] = (60, 90, 150)  # something leaning on them, 40 px out
    seen = np.ones((H, W), bool)
    near = near_differences(frame, plate, person, seen, 30, band_px=8, bridge_px=4)
    far = near_differences(frame, plate, person, seen, 30, band_px=60, bridge_px=4)
    assert not near[70:90, 160:180].any()
    assert far[70:90, 160:180].all()


def test_a_slow_hand_blocks_the_room_diff_even_inside_the_band():
    plate = WALL.copy()
    person = np.zeros((H, W), bool)
    person[60:120, 90:140] = True
    frame = plate.copy()
    frame[70:90, 140:160] = 20
    seen = np.ones((H, W), bool)
    block = np.zeros((H, W), bool)
    block[60:100, 136:170] = True
    got = near_differences(frame, plate, person, seen, 30, 60, bridge_px=4, block=block)
    assert not got[70:90, 140:160].any()


def test_config_defaults_keep_the_slow_hand_disc_smaller():
    cfg = Config()
    assert cfg.arm_hand_slow < cfg.arm_hand
    assert cfg.room_diff_body_px < cfg.room_diff_band_px
    assert replace(cfg, hand_fast_speed=3.0).hand_fast_speed == 3.0


def test_something_held_still_is_never_learned_into_the_room():
    e, frame, prob = held_object_scene()
    b = body_at(50)
    hands = [Hand(b.palm(True), 40.0, fast=False, body=b, left=True)]
    for i in range(1, 20):
        e.step(frame, prob, i * 0.1, hands=hands)
    assert (e.background.plate()[5:28, 47:53] == 200).all()


def both_hands_at(lx: float, rx: float) -> Body:
    b = body_at(lx)
    b.points[[16, 18, 20, 22]] = (rx, 30)
    b.visibility[:] = 1.0
    return b


def test_both_hands_are_followed_across_frames():
    hm = HandMotion(fast_speed=2.0, hold_s=0.3, min_visibility=0.5)
    hm.update(0.0, [both_hands_at(50, 150)])
    # the left hand waves, the right holds still
    hands = hm.update(0.1, [both_hands_at(75, 150)])
    assert [h.fast for h in hands] == [True, False]
    # the left hand drops out for a frame; the right must still find its own last position
    one = both_hands_at(75, 150)
    one.visibility[[15, 17, 19]] = 0.0
    hands = hm.update(0.2, [one])
    assert len(hands) == 2 and not hands[0].fast and hands[1].body is None


def test_an_evenly_darker_wall_away_from_the_body_isnt_taken_for_a_shadow():
    # the camera brightened this part of the wall less than the room's exposure estimate
    e, frame, prob = held_object_scene()
    frame[5:28, 47:53] = 200  # no bottle this time
    frame[60:120, 140:200] = 176  # 12% darker, from the torso's edge out to 60 px
    for t in (0.1, 0.2, 0.3):
        out = e.step(frame, prob, t, hands=[]).frame
    # right next to them it may be their shadow; beyond the tight band it's left alone
    assert (out[70:110, 150:200] == 176).all()


def held_by_segmenter():
    """The segmenter calls the bottle part of the person, and flags it as an object."""
    e, frame, prob = held_object_scene()
    prob[5:28, 47:53] = 1.0
    held = np.zeros((H, W), np.float32)
    held[5:28, 47:53] = 0.9
    return e, frame, prob, held


def test_an_object_the_segmenter_flags_in_a_still_hand_stays_visible():
    e, frame, prob, held = held_by_segmenter()
    b = body_at(50)
    hands = [Hand(b.palm(True), 40.0, fast=False, body=b, left=True)]
    for t in (0.1, 0.2, 0.3):
        out = e.step(frame, prob, t, hands=hands, held=held).frame
    assert (out[5:28, 47:53] == 20).all()
    assert (out[70:110, 95:135] == 200).all()


def test_an_object_in_a_waving_hand_vanishes_with_it():
    e, frame, prob, held = held_by_segmenter()
    hands = [Hand(np.array([50.0, 30.0]), 40.0, fast=True)]
    for t in (0.1, 0.2, 0.3):
        out = e.step(frame, prob, t, hands=hands, held=held).frame
    assert (out[5:28, 47:53] == 200).all()


def test_worn_things_away_from_the_hands_vanish_with_the_person():
    # something worn, flagged as an object, out of the still hand's reach (60 px)
    e, frame, prob, _ = held_by_segmenter()
    held = np.zeros((H, W), np.float32)
    held[100:115, 95:135] = 0.9
    b = body_at(50)
    hands = [Hand(b.palm(True), 40.0, fast=False, body=b, left=True)]
    for t in (0.1, 0.2, 0.3):
        out = e.step(frame, prob, t, hands=hands, held=held).frame
    assert (out[100:115, 95:135] == 200).all()


def test_worn_things_next_to_a_still_hand_vanish_with_the_person():
    # headphones within reach of the palm, but not touching it: still worn, not held
    e, frame, prob, _ = held_by_segmenter()
    b = body_at(50)
    palm = b.palm(True)
    held = np.zeros((H, W), np.float32)
    y, x = int(palm[1]), int(palm[0])
    held[y + 20 : y + 30, x - 5 : x + 5] = 0.9
    frame[y + 20 : y + 30, x - 5 : x + 5] = 20
    prob[y + 20 : y + 30, x - 5 : x + 5] = 1.0
    hands = [Hand(palm, 40.0, fast=False, body=b, left=True)]
    for t in (0.1, 0.2, 0.3):
        out = e.step(frame, prob, t, hands=hands, held=held).frame
    assert (out[y + 20 : y + 30, x - 5 : x + 5] == 200).all()
