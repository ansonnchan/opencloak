import numpy as np

from opencloak.core.mask import MaskHistory, drop_small_blobs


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
