import numpy as np

from opencloak.core.compositor import blend, distance_to, grow, soft_alpha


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
