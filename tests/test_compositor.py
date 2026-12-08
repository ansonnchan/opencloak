import numpy as np

from opencloak.core.compositor import Grain, blend, distance_to, grow, shimmer, soft_alpha


def test_grow_expands_the_mask():
    m = np.zeros((21, 21), bool)
    m[10, 10] = True
    g = grow(distance_to(m), 3)
    assert g[10, 13]
    assert not g[10, 15]


def test_empty_mask_gives_zero_alpha():
    a = soft_alpha(distance_to(np.zeros((30, 30), bool)), grow_px=5, feather_px=5)
    assert a.dtype == np.float32
    assert a.max() == 0


def test_alpha_is_solid_inside_and_soft_at_the_edge():
    m = np.zeros((60, 60), bool)
    m[20:40, 20:40] = True
    a = soft_alpha(distance_to(m), grow_px=2, feather_px=4)
    assert a[30, 30] == 1
    # grown ring is still solid
    assert a[30, 18] == 1
    assert 0 < a[30, 15] < 1
    assert a[0, 0] == 0


def test_blend_picks_plate_or_frame():
    frame = np.full((4, 4, 3), 10, np.uint8)
    plate = np.full((4, 4, 3), 200, np.uint8)
    ones = np.ones((4, 4), np.float32)
    assert (blend(frame, plate, ones) == 200).all()
    assert (blend(frame, plate, ones * 0) == 10).all()
    assert (blend(frame, plate, ones * 0.5) == 105).all()


def stripes() -> np.ndarray:
    img = np.zeros((40, 60, 3), np.uint8)
    img[:, ::4] = 255  # vertical lines, so a sideways shift shows
    return img


def test_shimmer_moves_pixels_only_inside_the_weight():
    img = stripes()
    weight = np.zeros((40, 60), np.float32)
    weight[10:30, 20:40] = 1.0
    out = shimmer(img, weight, strength=1.0, t=0.3, amp_px=3)
    assert (out[10:30, 20:40] != img[10:30, 20:40]).any()
    assert (out[:, :15] == img[:, :15]).all() and (out[:, 45:] == img[:, 45:]).all()


def test_no_shimmer_at_zero_strength():
    img = stripes()
    out = shimmer(img, np.ones((40, 60), np.float32), strength=0.0, t=0.3, amp_px=3)
    assert (out == img).all()


def test_grain_adds_noise_of_the_asked_strength_only_where_asked():
    img = np.full((100, 100, 3), 120, np.uint8)
    where = np.zeros((100, 100), bool)
    where[20:80, 20:80] = True
    out = Grain((100, 100)).apply(img, 5.0, where)
    inside = out[20:80, 20:80].astype(float)
    assert 4.3 <= inside.std() <= 5.7
    assert (out[:20] == 120).all() and (out[:, 85:] == 120).all()


def test_no_grain_at_zero_sigma():
    img = np.full((50, 50, 3), 120, np.uint8)
    assert Grain((50, 50)).apply(img, 0.0, np.ones((50, 50), bool)) is img
