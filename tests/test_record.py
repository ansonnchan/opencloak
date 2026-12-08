import numpy as np

from opencloak.app.record import Recorder, frames_due


def test_a_slow_frame_is_repeated_to_keep_real_time():
    # 30 fps video, app frame arrives 0.1 s after the last one was due
    n, nxt = frames_due(0.0, 0.1, 1 / 30, cap=30)
    assert n == 4 and nxt > 0.1


def test_a_fast_frame_is_skipped():
    n, nxt = frames_due(0.05, 0.04, 1 / 30, cap=30)
    assert n == 0 and nxt == 0.05


def test_a_long_stall_doesnt_freeze_the_video():
    n, nxt = frames_due(0.0, 10.0, 1 / 30, cap=30)
    assert n == 30 and 10.0 < nxt <= 10.0 + 1 / 30


def test_writes_an_mp4_and_a_gif(tmp_path):
    rec = Recorder(tmp_path, fps=30, gif_width=32, gif_fps=15)
    rec.start(0.0, (48, 64))
    for i in range(15):
        rec.add(np.full((48, 64, 3), i * 15, np.uint8), i / 30)
    rec.stop()
    rec.wait()
    assert [p.suffix for p in rec.saved] == [".mp4", ".gif"]
    assert all(p.stat().st_size > 0 for p in rec.saved)
    assert not rec.recording
