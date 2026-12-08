import argparse
import os
import time
from pathlib import Path

# quiet MediaPipe's native startup logs; must be set before it's imported
os.environ.setdefault("GLOG_minloglevel", "2")

import cv2  # noqa: E402

from opencloak.adapters.camera import Camera  # noqa: E402
from opencloak.adapters.segmentation import PersonSegmenter  # noqa: E402
from opencloak.app.hud import draw_debug, draw_hints  # noqa: E402
from opencloak.core.config import Config  # noqa: E402
from opencloak.core.engine import Engine  # noqa: E402

WINDOW = "OpenCloak"
OUTPUT = Path("output")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="opencloak", description="Snap and turn invisible.")
    p.add_argument("--camera", type=int, default=0, help="camera index")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--no-mirror", action="store_true", help="don't flip the image")
    p.add_argument("--debug", action="store_true", help="start with the debug HUD on")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config()
    segmenter = PersonSegmenter()
    debug = args.debug
    fps = 0.0
    engine: Engine | None = None
    t0 = time.monotonic()
    last = t0

    with Camera(args.camera, args.width, args.height, mirror=not args.no_mirror) as cam:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        while True:
            frame = cam.read()
            if frame is None:
                print("camera stopped sending frames")
                break
            # the camera may not honor the requested size, so size the engine from a real frame
            if engine is None or engine.background.h != frame.shape[0]:
                engine = Engine(frame.shape[:2], cfg)

            now = time.monotonic()
            prob = segmenter.person_prob(frame, int((now - t0) * 1000))
            res = engine.step(frame, prob, now)

            dt = now - last
            last = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1 / dt) if fps else 1 / dt

            view = res.frame.copy() if res.frame is frame else res.frame
            draw_hints(view, res.invisible, res.coverage < cfg.low_coverage)
            if debug:
                draw_debug(view, fps, res.coverage, res.alpha, res.seen)
            cv2.imshow(WINDOW, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord(" "):
                engine.toggle()
            elif key == ord("r"):
                engine.reset_background()
            elif key == ord("d"):
                debug = not debug
            elif key == ord("s"):
                OUTPUT.mkdir(exist_ok=True)
                path = OUTPUT / f"opencloak-{time.strftime('%Y%m%d-%H%M%S')}.png"
                cv2.imwrite(str(path), res.frame)
                print(f"saved {path}")
            # closing the window with the mouse should quit too
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break

    segmenter.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
