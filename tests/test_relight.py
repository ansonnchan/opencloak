from dataclasses import replace

import numpy as np

from opencloak.core.config import Config
from opencloak.core.engine import Engine
from opencloak.core.relight import local_gain

H, W = 120, 160


def person_box() -> np.ndarray:
    m = np.zeros((H, W), bool)
    m[50:90, 60:100] = True
    return m


def test_the_gain_carries_the_live_wall_into_the_hidden_area():
    plate = np.full((H, W, 3), 150, np.uint8)
    frame = np.full((H, W, 3), 172, np.uint8)  # the camera re-toned the wall ~15% brighter
    frame[person_box()] = 40
    g = local_gain(frame, plate, ~person_box(), 0.125, 0.25, 0.1)
    assert np.allclose(g[60:80, 70:90], 172 / 150, atol=0.02)


def test_something_moved_in_the_room_isnt_taken_for_light():
    plate = np.full((H, W, 3), 150, np.uint8)
    frame = plate.copy()
    frame[person_box()] = 40
    frame[10:40, 10:150] = (30, 90, 200)  # a coloured bag, not a change of light
    g = local_gain(frame, plate, ~person_box(), 0.125, 0.25, 0.1)
    assert np.allclose(g, 1.0, atol=0.02)


def test_with_nothing_to_measure_theres_no_gain():
    plate = np.full((H, W, 3), 150, np.uint8)
    assert local_gain(plate, plate, np.zeros((H, W), bool), 0.125, 0.25, 0.1) is None


CFG = Config(
    learn_after_frames=1,
    mask_grow_px=0,
    mask_feather_px=0,
    learn_margin_px=0,
    transition_s=0.1,
    bg_alpha=0.0,  # the learned room stays as first seen, like next to a person live
    shimmer=False,
    grain_match=False,
    # the brighter band below reaches 20 px out from the person; small frame, smaller cells
    relight_from_px=4,
    relight_to_px=20,
    relight_scale=0.25,
)


def hidden_area(cfg: Config) -> np.ndarray:
    e = Engine((H, W), cfg)
    e.step(np.full((H, W, 3), 150, np.uint8), np.zeros((H, W), np.float32), 0.0)
    frame = np.full((H, W, 3), 150, np.uint8)
    # the camera brightened the wall around them, not the whole frame (local tone mapping)
    frame[30:110, 40:120] = 172
    frame[person_box()] = 40
    prob = person_box().astype(np.float32)
    e.toggle()
    for t in (0.1, 0.2, 0.3):
        out = e.step(frame, prob, t).frame
    return out[55:85, 65:95]


def test_the_hidden_area_matches_the_live_wall_around_it():
    assert abs(float(np.median(hidden_area(CFG))) - 172) <= 3


def test_relight_can_be_turned_off():
    assert (hidden_area(replace(CFG, relight=False)) == 150).all()
