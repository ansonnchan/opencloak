import contextlib
import os
import shutil
import sys
import urllib.request
from pathlib import Path

_BASE = "https://storage.googleapis.com/mediapipe-models"
MODELS = {
    "selfie_segmenter.tflite": f"{_BASE}/image_segmenter/selfie_segmenter/float16/latest/"
    "selfie_segmenter.tflite",
    "selfie_multiclass_256x256.tflite": f"{_BASE}/image_segmenter/selfie_multiclass_256x256/"
    "float32/latest/selfie_multiclass_256x256.tflite",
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
    try:
        # a stalled connection would otherwise hang start-up forever
        with urllib.request.urlopen(MODELS[filename], timeout=30) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
    except OSError as e:
        raise RuntimeError(
            f"Couldn't download the {filename} model ({e}). The first launch needs the "
            f"internet; after that it's kept in {path.parent}."
        ) from e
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
