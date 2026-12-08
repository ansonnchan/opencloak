import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from opencloak.adapters.models import ensure_model, quiet_native_logs


class PersonSegmenter:
    """MediaPipe selfie segmenter: one combined mask for everyone in frame."""

    def __init__(self):
        options = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model("selfie_segmenter.tflite"))),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True,
        )
        with quiet_native_logs():
            self._seg = vision.ImageSegmenter.create_from_options(options)
        self._last_ms = -1

    def person_prob(self, frame_bgr: np.ndarray, timestamp_ms: int) -> np.ndarray:
        """HxW float32 in [0, 1], same size as the frame."""
        # VIDEO mode rejects repeated or backwards timestamps
        timestamp_ms = max(timestamp_ms, self._last_ms + 1)
        self._last_ms = timestamp_ms
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._seg.segment_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms
        )
        # the last mask is the person class (single-mask models have only that one)
        mask = result.confidence_masks[-1].numpy_view()
        return mask.reshape(mask.shape[:2]).astype(np.float32, copy=False)

    def close(self) -> None:
        self._seg.close()
