# PyInstaller needs a script to start from; the app itself lives in the package
import os
from pathlib import Path

# PyInstaller points matplotlib (pulled in by mediapipe) at a fresh temp dir every launch, so it
# rebuilt its font cache each time: ~15 s of nothing on screen. Keep the cache between launches.
os.environ["MPLCONFIGDIR"] = str(Path.home() / "Library" / "Caches" / "OpenCloak" / "matplotlib")

from opencloak.app.__main__ import main  # noqa: E402

main()
