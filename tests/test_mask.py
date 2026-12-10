import numpy as np

from opencloak.core.body import Body
from opencloak.core.mask import (
    MaskHistory,
    ShadowRule,
    arm_mask,
    body_masks,
    drop_small_blobs,
    keep_attached,
    near_differences,
    shadow_like,
    split_by_people,
)


def test_drops_specks_and_keeps_the_body():
    m = np.zeros((100, 100), bool)
    m[20:80, 30:60] = True  # body, 18% of frame
    m[5:8, 90:93] = True  # speck, 0.09%
    out = drop_small_blobs(m, min_area_frac=0.005)
    assert out[50, 45]
    assert not out[6, 91]


def test_keeps_a_separate_hand_if_big_enough():
    m = np.zeros((100, 100), bool)
    m[20:80, 30:60] = True
    m[10:18, 75:83] = True  # detached hand, 0.64%
    out = drop_small_blobs(m, min_area_frac=0.005)
    assert out[14, 79]


def test_empty_mask_stays_empty():
    assert not drop_small_blobs(np.zeros((10, 10), bool), 0.01).any()


def test_history_covers_recent_positions_then_forgets():
    h = MaskHistory(2)
    a = np.zeros((4, 4), bool)
    a[0, 0] = True
    b = np.zeros((4, 4), bool)
    b[3, 3] = True
    h.push(a)
    both = h.push(b)
    assert both[0, 0] and both[3, 3]
    only_b = h.push(b)
    assert not only_b[0, 0]


def test_history_does_not_modify_inputs():
    h = MaskHistory(2)
    a = np.zeros((4, 4), bool)
    b = np.ones((4, 4), bool)
    h.push(a)
    h.push(b)
    assert not a.any()


def _rect(shape, y0, y1, x0, x1):
    m = np.zeros(shape, bool)
    m[y0:y1, x0:x1] = True
    return m


def test_split_gives_each_person_their_own_outline():
    shape = (200, 400)
    selfie = _rect(shape, 40, 200, 40, 140) | _rect(shape, 40, 200, 260, 360)
    # pose masks are rougher and a bit smaller than the selfie outline
    pose_a = _rect(shape, 60, 190, 60, 120).astype(np.float32)
    pose_b = _rect(shape, 60, 190, 280, 340).astype(np.float32)
    (a, b), rest = split_by_people(selfie, [pose_a, pose_b], 0.5, max_assign_px=40)
    assert a[100, 45] and not a[100, 300]
    assert b[100, 355] and not b[100, 100]
    assert not rest.any()


def test_split_leaves_far_away_blobs_unassigned():
    shape = (200, 400)
    selfie = _rect(shape, 40, 200, 40, 140) | _rect(shape, 40, 200, 300, 380)
    pose_a = _rect(shape, 60, 190, 60, 120).astype(np.float32)
    (a,), rest = split_by_people(selfie, [pose_a], 0.5, max_assign_px=40)
    assert not a[100, 340]
    assert rest[100, 340]


def test_split_keeps_a_person_the_selfie_model_missed():
    shape = (200, 400)
    selfie = np.zeros(shape, bool)
    pose_a = _rect(shape, 60, 190, 60, 120).astype(np.float32)
    (a,), _ = split_by_people(selfie, [pose_a], 0.5, max_assign_px=40)
    assert a[100, 90]


def test_split_with_no_poses_leaves_everything_unassigned():
    selfie = _rect((50, 50), 10, 40, 10, 40)
    masks, rest = split_by_people(selfie, [], 0.5, max_assign_px=40)
    assert masks == [] and (rest == selfie).all()


def arm_body(vis: float = 1.0) -> Body:
    """Shoulders 100 px apart at y=50, left arm straight out to the left."""
    p = np.zeros((33, 2), np.float32)
    p[11], p[12] = (150, 50), (250, 50)
    p[13], p[15] = (90, 50), (30, 50)
    p[17] = p[19] = p[21] = (20, 50)
    p[14] = p[16] = p[18] = p[20] = p[22] = (250, 50)
    v = np.full(33, vis, np.float32)
    v[[14, 16, 18, 20, 22]] = 0.0  # right arm not visible
    return Body(p, v)


def test_arm_mask_follows_a_visible_arm():
    m = arm_mask([arm_body()], (100, 300), width=0.2, hand=0.15, min_visibility=0.5)
    # along the arm, a band ~0.2 shoulder widths (20 px) thick
    assert m[50, 30:150].all()
    assert m[41, 60] and not m[35, 60]
    # the hidden right arm is skipped
    assert not m[50, 260:].any()


def test_arm_mask_skips_arms_the_model_is_guessing():
    assert not arm_mask([arm_body(vis=0.2)], (100, 300), 0.2, 0.15, 0.5).any()


def bright_wall_scene():
    plate = np.full((80, 120, 3), 200, np.uint8)
    person = np.zeros((80, 120), bool)
    person[20:80, 40:70] = True
    return plate, person


def test_room_diff_ignores_a_lighting_change_next_to_the_body():
    # the wall beside the person brightened 17%: 35 levels, but every channel alike
    plate, person = bright_wall_scene()
    frame = plate.copy()
    frame[20:80, 70:100] = 235
    seen = np.ones((80, 120), bool)
    assert not near_differences(frame, plate, person, seen, 30, 250).any()


def test_room_diff_catches_a_hand_next_to_the_body():
    plate, person = bright_wall_scene()
    frame = plate.copy()
    frame[30:50, 70:90] = (120, 150, 200)  # skin on a white wall: colour shifts unevenly
    seen = np.ones((80, 120), bool)
    assert near_differences(frame, plate, person, seen, 30, 250)[34:46, 74:86].all()


RULE = ShadowRule(min_drop=0.08, max_drop=0.7, max_spread=0.15, min_level=10)


def px(*bgr) -> np.ndarray:
    return np.array([[bgr]], np.uint8)


def test_shadow_like_is_an_even_darkening():
    wall = px(200, 200, 200)
    assert shadow_like(px(170, 170, 170), wall, RULE).all()
    # a skin-coloured hand darkens the channels unevenly
    assert not shadow_like(px(120, 150, 190), wall, RULE).any()
    # barely darker: noise or exposure jitter
    assert not shadow_like(px(192, 192, 192), wall, RULE).any()
    # near black: a dark object, not a shadow
    assert not shadow_like(px(30, 30, 30), wall, RULE).any()


def test_room_diff_hides_a_soft_shadow_only_when_asked():
    plate, person = bright_wall_scene()
    frame = plate.copy()
    frame[20:80, 70:100] = 178  # 11% darker: under the level, but a shadow
    seen = np.ones((80, 120), bool)
    assert not near_differences(frame, plate, person, seen, 30, 250).any()
    got = near_differences(frame, plate, person, seen, 30, 250, shadow=RULE)
    assert got[24:76, 74:96].all()


def test_body_masks_join_everyone_the_pose_model_sees():
    a = np.zeros((10, 20), np.float32)
    a[2:5, 2:5] = 0.9
    b = np.zeros((10, 20), np.float32)
    b[2:5, 12:15] = 0.3
    pts, vis = np.zeros((33, 2), np.float32), np.ones(33, np.float32)
    m = body_masks([Body(pts, vis, a), Body(pts, vis, b), Body(pts, vis)], (10, 20), 0.5)
    assert m[2:5, 2:5].all()
    # unsure pixels and bodies without a mask add nothing
    assert m.sum() == 9


def test_body_masks_skip_a_mask_from_another_frame_size():
    pts, vis = np.zeros((33, 2), np.float32), np.ones(33, np.float32)
    old = Body(pts, vis, np.ones((5, 5), np.float32))
    assert not body_masks([old], (10, 20), 0.5).any()


def test_a_blob_with_no_skin_or_hair_isnt_a_person():
    prob = np.zeros((60, 80), np.float32)
    prob[10:40, 10:30] = 0.9  # a person: their face is skin
    prob[40:55, 50:75] = 0.9  # a dark chair, all "clothes"
    bare = np.zeros((60, 80), bool)
    bare[10:18, 14:26] = True
    out = keep_attached(prob, bare, 0.5, 0.02)
    assert (out[10:40, 10:30] == 0.9).all()
    assert (out[40:55, 50:75] == 0).all()


def test_headphones_touching_the_head_stay_with_the_person():
    prob = np.zeros((60, 80), np.float32)
    prob[10:40, 10:30] = 0.9
    prob[12:20, 30:34] = 0.9  # headphones, touching the head
    bare = np.zeros((60, 80), bool)
    bare[10:18, 14:26] = True
    assert (keep_attached(prob, bare, 0.5, 0.02)[12:20, 30:34] == 0.9).all()
