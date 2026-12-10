import numpy as np

from opencloak.core.config import Config
from opencloak.core.engine import Engine

H, W = 60, 120
CFG = Config(
    learn_after_frames=1,
    mask_grow_px=0,
    mask_feather_px=0,
    learn_margin_px=0,
    learn_margin_known_px=20,
    bg_alpha=0.5,
    shadows=False,
    exposure_match=False,
    grain_match=False,
)
WALL = np.full((H, W, 3), 200, np.uint8)


def person_left() -> np.ndarray:
    prob = np.zeros((H, W), np.float32)
    prob[10:60, 10:40] = 1.0
    return prob


def lit_by_them(engine: Engine) -> None:
    """Someone on the left, the wall just right of them a little darker (their soft shadow)."""
    frame = WALL.copy()
    frame[10:60, 10:40] = 60
    frame[10:60, 40:55] = 188
    for i in range(1, 6):
        engine.step(frame, person_left(), now=i * 0.1)


def test_once_the_room_is_known_the_wall_next_to_someone_isnt_learned():
    e = Engine((H, W), CFG)
    e.step(WALL, np.zeros((H, W), np.float32), now=0.0)
    lit_by_them(e)
    assert (e.background.plate()[10:60, 40:55] == 200).all()
    # farther away it still follows the room
    assert e.background.coverage == 1.0


def test_while_the_room_is_unknown_it_learns_right_up_to_them():
    e = Engine((H, W), CFG)
    lit_by_them(e)
    assert e.background.seen[10:60, 40:55].all()
