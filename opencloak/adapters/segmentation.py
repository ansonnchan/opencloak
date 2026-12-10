import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from opencloak.adapters.models import ensure_model, quiet_native_logs
from opencloak.core.config import DEFAULT, Config
from opencloak.core.mask import keep_attached

# multiclass categories: 0 background, 1 hair, 2 body skin, 3 face skin, 4 clothes, 5 others
_BACKGROUND, _HAIR, _BODY_SKIN, _FACE_SKIN, _OTHERS = 0, 1, 2, 3, 5


class PersonSegmenter:
    """One combined person mask for everyone in frame. With multiclass (the default), also
    `held`: where the model sees an object or accessory rather than the person themselves."""

    def __init__(self, multiclass: bool = True, cfg: Config = DEFAULT):
        self.cfg = cfg
        self.multiclass = False
        self.held: np.ndarray | None = None
        if multiclass:
            try:
                # ~10 ms on a MacBook's GPU, ~120 ms on its CPU: too slow there, so no CPU try
                self._seg = _create("selfie_multiclass_256x256.tflite", BaseOptions.Delegate.GPU)
                self.multiclass = True
            except (RuntimeError, ValueError) as e:
                print(f"no GPU for the multiclass segmenter ({e}); held objects will vanish too")
        if not self.multiclass:
            self._seg = _create("selfie_segmenter.tflite", BaseOptions.Delegate.CPU)
        self._last_ms = -1

    def person_prob(self, frame_bgr: np.ndarray, timestamp_ms: int) -> np.ndarray:
        """HxW float32 in [0, 1], same size as the frame. Updates `held` too."""
        # VIDEO mode rejects repeated or backwards timestamps
        timestamp_ms = max(timestamp_ms, self._last_ms + 1)
        self._last_ms = timestamp_ms
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._seg.segment_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms
        )
        masks = result.confidence_masks
        if not self.multiclass:
            # the last mask is the person class (single-mask models have only that one)
            return _plain(masks[-1])
        # anything that isn't background is the person, accessories included (headphones
        # vanish with you); the engine only drops "others" near a still hand
        self.held = _plain(masks[_OTHERS])
        person = 1.0 - _plain(masks[_BACKGROUND])
        # a chair or a coat on a hook is "clothes" or "others" too (seen live: an empty room's
        # chair held up the start-up capture); only what has hair or skin on it is someone
        bare = _plain(masks[_HAIR]) + _plain(masks[_BODY_SKIN]) + _plain(masks[_FACE_SKIN])
        return keep_attached(
            person, bare > 0.5, self.cfg.mask_threshold, self.cfg.person_min_bare_frac
        )

    def close(self) -> None:
        self._seg.close()


def _create(model: str, delegate) -> vision.ImageSegmenter:
    options = vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=str(ensure_model(model)), delegate=delegate),
        running_mode=vision.RunningMode.VIDEO,
        output_confidence_masks=True,
    )
    with quiet_native_logs():
        return vision.ImageSegmenter.create_from_options(options)


def _plain(mask: mp.Image) -> np.ndarray:
    m = mask.numpy_view()
    return m.reshape(m.shape[:2]).astype(np.float32, copy=False)
