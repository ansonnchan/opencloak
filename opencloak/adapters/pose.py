import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from opencloak.adapters.models import ensure_model, quiet_native_logs
from opencloak.core.body import Body

# landmarks come back normalized, and the model works at 256px anyway
DETECT_WIDTH = 640


class PoseDetector:
    """MediaPipe pose landmarks, returned as Bodies in full-frame pixels."""

    def __init__(self, max_people: int = 1):
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=str(ensure_model("pose_landmarker_lite.task"))
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=max_people,
        )
        with quiet_native_logs():
            self._det = vision.PoseLandmarker.create_from_options(options)
        self._last_ms = -1

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[Body]:
        # VIDEO mode rejects repeated or backwards timestamps
        timestamp_ms = max(timestamp_ms, self._last_ms + 1)
        self._last_ms = timestamp_ms
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, DETECT_WIDTH / w)
        small = cv2.resize(frame_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        result = self._det.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms
        )
        return [
            Body(
                np.array([(lm.x * w, lm.y * h) for lm in pose], np.float32),
                np.array([lm.visibility or 0.0 for lm in pose], np.float32),
            )
            for pose in result.pose_landmarks
        ]

    def close(self) -> None:
        self._det.close()
