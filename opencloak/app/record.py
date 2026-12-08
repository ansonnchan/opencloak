import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np


def frames_due(next_t: float, now: float, period: float, cap: int) -> tuple[int, float]:
    """How many copies of the frame shown at `now` a fixed-rate video needs, and the next due
    time. The app's frame rate wanders (25-40 fps); the file plays at a fixed one."""
    n = 0
    while next_t <= now:
        n += 1
        next_t += period
    if n > cap:
        # after a long stall, don't freeze the video on one frame; skip ahead
        next_t = now + period
        n = cap
    return n, next_t


class Recorder:
    """V: the composited output (no HUD) to an MP4, plus a small GIF of the start of the clip."""

    def __init__(
        self,
        folder: Path,
        fps: float = 30,
        gif_width: int = 480,
        gif_fps: float = 15,
        gif_max_s: float = 15,
    ):
        self.folder = folder
        self.fps, self.gif_fps = fps, gif_fps
        self.gif_width = gif_width
        self.gif_max_frames = int(gif_max_s * gif_fps)
        self.started: float | None = None
        self._thread: threading.Thread | None = None
        self.saved: list[Path] = []

    @property
    def recording(self) -> bool:
        return self.started is not None

    def start(self, now: float, shape: tuple[int, int]) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        self.wait()
        stem = self.folder / f"opencloak-{time.strftime('%Y%m%d-%H%M%S')}"
        self._mp4, self._gif = stem.with_suffix(".mp4"), stem.with_suffix(".gif")
        h, w = shape
        self._writer = cv2.VideoWriter(
            str(self._mp4), cv2.VideoWriter_fourcc(*"avc1"), self.fps, (w, h)
        )
        if not self._writer.isOpened():
            # no H.264 encoder in this OpenCV build; mp4v plays in VLC, not QuickTime
            self._writer = cv2.VideoWriter(
                str(self._mp4), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h)
            )
        self._gif_size = (self.gif_width, round(h * self.gif_width / w))
        self._gif_frames: list[np.ndarray] = []
        self._next = self._next_gif = now
        # encoding costs ~4 ms a frame at 720p; done off the main loop so fps doesn't drop
        self._queue: queue.Queue = queue.Queue(maxsize=int(self.fps * 2))
        self._thread = threading.Thread(target=self._write, daemon=True)
        self._thread.start()
        self.started = now

    def add(self, frame: np.ndarray, now: float) -> None:
        if self.started is None:
            return
        n, self._next = frames_due(self._next, now, 1 / self.fps, cap=int(self.fps))
        if n:
            try:
                self._queue.put_nowait((frame.copy(), n))
            except queue.Full:
                # the encoder fell behind; a dropped frame beats a stalled app
                pass
        if len(self._gif_frames) < self.gif_max_frames:
            k, self._next_gif = frames_due(self._next_gif, now, 1 / self.gif_fps, cap=1)
            if k:
                small = cv2.resize(frame, self._gif_size, interpolation=cv2.INTER_AREA)
                self._gif_frames.append(small)

    def stop(self) -> None:
        """Finishes writing in the background; `saved` lists the files once done."""
        if self.started is None:
            return
        self.started = None
        self._queue.put(None)

    def wait(self) -> None:
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def _write(self) -> None:
        while (item := self._queue.get()) is not None:
            frame, n = item
            for _ in range(n):
                self._writer.write(frame)
        self._writer.release()
        saved = [self._mp4]
        if self._gif_frames:
            anim = cv2.Animation()
            anim.frames = self._gif_frames
            anim.durations = [round(1000 / self.gif_fps)] * len(self._gif_frames)
            anim.loop_count = 0
            if cv2.imwriteanimation(str(self._gif), anim):
                saved.append(self._gif)
        self.saved = saved
        print("saved " + ", ".join(str(p) for p in saved))
