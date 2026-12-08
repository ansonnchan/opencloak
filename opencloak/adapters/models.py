import os
import urllib.request
from pathlib import Path

MODELS = {
    "selfie_segmenter": "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "selfie_segmenter/float16/latest/selfie_segmenter.tflite",
}


def models_dir() -> Path:
    # outside the repo so installed copies (uv tool install) share one download
    return Path(os.environ.get("OPENCLOAK_MODELS", Path.home() / ".cache" / "opencloak"))


def ensure_model(name: str) -> Path:
    path = models_dir() / f"{name}.tflite"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {name} model...")
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(MODELS[name], tmp)
    # rename last so a cut-off download never looks finished
    tmp.rename(path)
    return path
