import numpy as np

from opencloak.core.background import BackgroundModel
from opencloak.core.config import Config

H, W = 40, 60
CFG = Config(learn_after_frames=1, bg_alpha=0.5, fill_every_frames=1)


def solid(v: int) -> np.ndarray:
    return np.full((H, W, 3), v, np.uint8)


def no_one() -> np.ndarray:
    return np.zeros((H, W), bool)


def test_learns_clear_pixels_on_first_sight():
    bg = BackgroundModel((H, W), CFG)
    bg.update(solid(120), no_one())
    assert bg.coverage == 1.0
    assert (bg.plate() == 120).all()


def test_never_learns_where_a_person_is():
    bg = BackgroundModel((H, W), CFG)
    person = no_one()
    person[:, :30] = True
    bg.update(solid(200), person)
    assert not bg.seen[:, :30].any()
    assert bg.seen[:, 30:].all()
    assert bg.coverage == 0.5


def test_waits_for_a_clear_streak_before_learning():
    bg = BackgroundModel((H, W), Config(learn_after_frames=3))
    for _ in range(2):
        bg.update(solid(50), no_one())
    assert bg.coverage == 0.0
    bg.update(solid(50), no_one())
    assert bg.coverage == 1.0


def test_streak_restarts_after_a_person_passes():
    bg = BackgroundModel((H, W), Config(learn_after_frames=2))
    everyone = np.ones((H, W), bool)
    bg.update(solid(50), no_one())
    bg.update(solid(50), everyone)
    bg.update(solid(50), no_one())
    assert bg.coverage == 0.0


def test_ema_drifts_toward_new_light():
    # a lamp on one spot; the rest holds, so it isn't read as the camera's exposure changing
    bg = BackgroundModel((H, W), Config(learn_after_frames=1, bg_alpha=0.5))
    bg.update(solid(100), no_one())
    lit = solid(100)
    lit[:10, :10] = 200
    # the jump itself is motion; it's learned once it holds still
    bg.update(lit, no_one())
    bg.update(lit, no_one())
    plate = bg.plate()
    assert (plate[:10, :10] == 150).all()
    assert (plate[20:, 20:] == 100).all()


def test_patches_learned_at_different_exposures_meet_without_a_seam():
    bg = BackgroundModel((H, W), CFG)
    bg.update(solid(100), no_one())
    # someone on the left while the camera brightens 20%; the right is re-learned at 120
    for _ in range(6):
        frame = solid(120)
        frame[:, :20] = 30
        bg.update(frame, left_person())
    plate = bg.plate().astype(int)
    # both sides at today's exposure, right up to the edge between them (the coarse
    # exposure map used to leave a band of blocks along it)
    assert (abs(plate[:, 14:26, 0] - 120) <= 1).all()


def test_plate_fills_unseen_spots_from_neighbours():
    bg = BackgroundModel((H, W), Config(learn_after_frames=1, fill_scale=1.0))
    person = no_one()
    person[15:25, 25:35] = True
    bg.update(solid(90), person)
    plate = bg.plate()
    hole = plate[15:25, 25:35]
    # filled from a uniform 90 surrounding, so the hole should land near 90, not black
    assert abs(int(hole.mean()) - 90) <= 5


def test_reset_forgets_everything():
    bg = BackgroundModel((H, W), CFG)
    bg.update(solid(80), no_one())
    bg.reset()
    assert bg.coverage == 0.0


def test_fill_has_no_dark_ring_at_reduced_scale():
    # unknown pixels are stored as black; they must not bleed into the fill when downscaled
    bg = BackgroundModel((120, 160), Config(learn_after_frames=1, fill_scale=0.25))
    person = np.zeros((120, 160), bool)
    person[30:110, 50:110] = True
    bg.update(np.full((120, 160, 3), 200, np.uint8), person)
    hole = bg.plate()[30:110, 50:110]
    assert hole.min() >= 190


def test_fill_blends_between_both_sides():
    bg = BackgroundModel((80, 120), Config(learn_after_frames=1, fill_scale=0.5))
    frame = np.zeros((80, 120, 3), np.uint8)
    frame[:, :60] = 200
    frame[:, 60:] = 100
    person = np.zeros((80, 120), bool)
    person[:, 40:80] = True
    bg.update(frame, person)
    hole = bg.plate()[:, 40:80].astype(int)
    assert hole.min() >= 95 and hole.max() <= 205


def left_person() -> np.ndarray:
    person = no_one()
    person[:, :20] = True
    return person


def test_area_behind_someone_follows_the_camera_exposure():
    bg = BackgroundModel((H, W), CFG)
    bg.update(solid(100), no_one())
    # someone sits down on the left; the camera darkens the whole picture by 10%
    for _ in range(5):
        frame = solid(90)
        frame[:, :20] = 30
        bg.update(frame, left_person())
    plate = bg.plate()
    # the left was learned at the old exposure, but is shown at the new one
    assert abs(int(plate[20, 5, 0]) - 90) <= 1
    assert abs(int(plate[20, 50, 0]) - 90) <= 1


def test_without_matching_the_hidden_area_keeps_the_old_exposure():
    bg = BackgroundModel((H, W), Config(learn_after_frames=1, bg_alpha=0.5, exposure_match=False))
    bg.update(solid(100), no_one())
    for _ in range(5):
        frame = solid(90)
        frame[:, :20] = 30
        bg.update(frame, left_person())
    assert bg.plate()[20, 5, 0] == 100


def test_a_person_changing_does_not_move_the_exposure():
    bg = BackgroundModel((H, W), CFG)
    bg.update(solid(100), no_one())
    for v in (20, 200, 50, 220):
        frame = solid(100)
        frame[:, :20] = v
        bg.update(frame, left_person())
    assert (bg.plate() == 100).all()


def test_exposure_correction_is_capped():
    bg = BackgroundModel((H, W), Config(learn_after_frames=1, exposure_max_change=0.25))
    bg.update(solid(100), no_one())
    frame = solid(200)
    frame[:, :20] = 30
    for _ in range(3):
        bg.update(frame, left_person())
    assert bg.plate()[20, 5, 0] == 125


def test_does_not_learn_something_moving_through():
    bg = BackgroundModel((H, W), CFG)
    bg.update(solid(100), no_one())
    for x in range(0, 50, 10):
        # a blurred hand the segmenter missed, sweeping across
        frame = solid(100)
        frame[10:30, x : x + 10] = 220
        bg.update(frame, no_one())
    assert (bg.plate() == 100).all()


def test_learns_a_change_that_holds_still():
    # a bag set down: it differs from before, but it stays put
    bg = BackgroundModel((H, W), CFG)
    bg.update(solid(100), no_one())
    frame = solid(100)
    frame[10:30, 10:20] = 220
    for _ in range(3):
        bg.update(frame, no_one())
    assert bg.plate()[20, 15, 0] > 150


def test_a_shadow_next_to_someone_is_not_learned():
    from opencloak.core.mask import ShadowRule

    rule = ShadowRule(0.08, 0.7, 0.15, 10)
    bg = BackgroundModel((H, W), CFG)
    bg.update(solid(200), no_one())
    frame = solid(200)
    # their shadow on the wall beside them (a small share of the room, as in real life; half
    # the room darkening would read as the camera's exposure changing)
    frame[:, 20:28] = 160
    near = no_one()
    near[:, :60] = True
    for _ in range(5):
        bg.update(frame, left_person(), near, rule)
    assert (bg.plate()[:, 20:28] == 200).all()
    # the same darkening far from anyone is a real change, and gets learned
    for _ in range(5):
        bg.update(frame, no_one())
    assert bg.plate()[20, 24, 0] < 200


def test_measures_the_live_sensor_noise():
    rng = np.random.default_rng(1)
    bg = BackgroundModel(
        (80, 120), Config(learn_after_frames=1, bg_alpha=0.05, grain_every_frames=1)
    )
    for _ in range(40):
        noisy = 120 + rng.normal(0, 4, (80, 120, 3))
        bg.update(noisy.clip(0, 255).astype(np.uint8), np.zeros((80, 120), bool))
    assert 3.4 <= bg.noise <= 4.6


def test_a_clean_picture_has_no_noise():
    bg = BackgroundModel((80, 120), Config(learn_after_frames=1, grain_every_frames=1))
    for _ in range(5):
        bg.update(np.full((80, 120, 3), 120, np.uint8), np.zeros((80, 120), bool))
    assert bg.noise == 0


def test_learning_pauses_while_the_exposure_cant_be_told():
    bg = BackgroundModel((H, W), CFG)
    bg.update(solid(235), no_one())
    # someone sits on the left; the camera brightens and the white wall clips
    for _ in range(5):
        frame = solid(255)
        frame[:, :20] = 30
        bg.update(frame, left_person())
    assert not bg.exposure_tracked
    # the wall wasn't re-learned at an unknown level
    assert (bg.plate()[:, 30:] == 235).all()


def test_a_room_that_is_clipped_from_the_start_is_still_learned():
    bg = BackgroundModel((H, W), CFG)
    for _ in range(3):
        bg.update(solid(255), no_one())
    assert bg.coverage == 1.0


def test_grain_strength_ignores_a_mismatch_with_the_learned_room():
    rng = np.random.default_rng(0)
    h, w = 120, 160
    bg = BackgroundModel((h, w), Config(learn_after_frames=1, grain_every_frames=1))
    wall = np.full((h, w, 3), 150.0)
    bg.update(wall.astype(np.uint8), np.zeros((h, w), bool))
    # the live room drifts from the learned one in a smooth, uneven way (not the camera's
    # whole-frame exposure), with sensor noise of 2 on top
    drift = np.linspace(0.85, 1.15, w)[None, :, None]
    for _ in range(20):
        frame = (wall * drift + rng.normal(0, 2, wall.shape)).clip(0, 255).astype(np.uint8)
        bg.update(frame, np.zeros((h, w), bool))
    assert 1.4 < bg.noise < 2.6
