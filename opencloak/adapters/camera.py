import time

import cv2
import numpy as np


class Camera:
    def __init__(
        self,
        index: int = 0,
        width: int = 1280,
        height: int = 720,
        mirror: bool = True,
        wait_s: float = 30.0,
    ):
        self.mirror = mirror
        self._cap = cv2.VideoCapture(index)
        # on first launch macOS shows the camera prompt and the open fails meanwhile; once
        # allowed, a fresh open works, so keep trying while the user answers
        deadline = time.monotonic() + wait_s
        while not self._cap.isOpened() and time.monotonic() < deadline:
            time.sleep(0.5)
            self._cap = cv2.VideoCapture(index)
        if not self._cap.isOpened():
            raise RuntimeError(
                f"Can't open camera {index}. Allow camera access for OpenCloak (or, when run "
                "from a terminal, for the terminal) in System Settings > Privacy & Security > "
                "Camera, then start it again."
            )
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def read(self) -> np.ndarray | None:
        ok, frame = self._cap.read()
        if not ok:
            return None
        # mirror so moving left looks like moving left
        return cv2.flip(frame, 1) if self.mirror else frame

    def close(self) -> None:
        self._cap.release()

    def __enter__(self) -> "Camera":
        return self

    def __exit__(self, *_) -> None:
        self.close()
