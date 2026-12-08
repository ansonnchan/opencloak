import contextlib
import os
import sys
import urllib.request
from pathlib import Path

_BASE = "https://storage.googleapis.com/mediapipe-models"
MODELS = {
    "selfie_segmenter.tflite": f"{_BASE}/image_segmenter/selfie_segmenter/float16/latest/"
    "selfie_segmenter.tflite",
    "pose_landmarker_lite.task": f"{_BASE}/pose_landmarker/pose_landmarker_lite/float16/latest/"
    "pose_landmarker_lite.task",
}


def models_dir() -> Path:
    # outside the repo so installed copies (uv tool install) share one download
    return Path(os.environ.get("OPENCLOAK_MODELS", Path.home() / ".cache" / "opencloak"))


def ensure_model(filename: str) -> Path:
    path = models_dir() / filename
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {filename}...")
    tmp = path.with_name(path.name + ".part")
    urllib.request.urlretrieve(MODELS[filename], tmp)
    # rename last so a cut-off download never looks finished
    tmp.rename(path)
    return path


@contextlib.contextmanager
def quiet_native_logs():
    """Silence C++ stderr while a model loads (LiteRT prints ~40 harmless warnings)."""
    # Python exceptions still raise normally; only the native library's chatter is dropped
    sys.stderr.flush()
    saved = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(devnull)
        os.close(saved)
