# PyInstaller needs a script to start from; the app itself lives in the package
import os
import subprocess
import sys
import traceback
from pathlib import Path

LOG = Path.home() / "Library" / "Logs" / "OpenCloak.log"
CACHE = Path.home() / "Library" / "Caches" / "OpenCloak"

# PyInstaller points matplotlib (pulled in by mediapipe) at a fresh temp dir every launch, so it
# rebuilt its font cache each time: ~15 s of nothing on screen. Keep the cache between launches.
os.environ["MPLCONFIGDIR"] = str(CACHE / "matplotlib")


def alert(message: str) -> None:
    # the .app has no console, so a failure would otherwise just quit silently
    script = (
        "on run argv\n"
        'display alert "OpenCloak couldn\'t start" message (item 1 of argv) as critical\n'
        "end run"
    )
    subprocess.run(["osascript", "-e", script, message], check=False)


def run() -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log = open(LOG, "w", buffering=1)  # noqa: SIM115 - stays open for the whole run
    sys.stdout = sys.stderr = log
    try:
        from opencloak.app.__main__ import main

        main()
    except SystemExit as e:
        # config errors exit with a message; a plain exit (code 0 or None) is fine
        if isinstance(e.code, str):
            print(e.code)
            alert(e.code)
        raise
    except Exception as e:
        traceback.print_exc()
        alert(f"{e}\n\nDetails are in {LOG}.")
        sys.exit(1)


run()
