import sys
from pathlib import Path

import opencloak

MOVIES = Path.home() / "Movies" / "OpenCloak"


def save_folders(
    package_dir: Path = Path(opencloak.__file__).parent, frozen: bool | None = None
) -> tuple[Path, Path]:
    """(recordings and screenshots, debug dumps). In a git clone both sit in the repo, wherever
    you run from; the .app and installed copies have no repo, so they use ~/Movies."""
    if frozen is None:
        frozen = getattr(sys, "frozen", False)
    root = package_dir.parent
    if not frozen and (root / "pyproject.toml").exists():
        return root / "recordings", root / "output"
    return MOVIES, MOVIES
