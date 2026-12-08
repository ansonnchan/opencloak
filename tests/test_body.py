import numpy as np

from opencloak.core.body import L_SHOULDER, R_SHOULDER, Body


def body_at(x: float, y: float) -> Body:
    p = np.zeros((33, 2), np.float32)
    p[L_SHOULDER], p[R_SHOULDER] = (x - 20, y), (x + 20, y)
    return Body(p, np.ones(33, np.float32))


def test_a_body_the_segmenter_also_sees_counts():
    prob = np.zeros((100, 100), np.float32)
    prob[40:100, 30:70] = 0.9
    assert body_at(50, 40).on_person(prob, 0.5)


def test_a_body_found_in_a_bag_does_not_count():
    # pose found shoulders on the desk, but the segmenter sees nobody there
    prob = np.zeros((100, 100), np.float32)
    prob[40:100, 0:20] = 0.9
    assert not body_at(70, 40).on_person(prob, 0.5)


def test_a_body_partly_off_frame_is_checked_inside_it():
    prob = np.zeros((100, 100), np.float32)
    prob[80:, 80:] = 0.9
    assert body_at(110, 95).on_person(prob, 0.5)
