import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# quiet MediaPipe's native startup logs; must be set before it's imported
os.environ.setdefault("GLOG_minloglevel", "2")

import cv2  # noqa: E402

from opencloak.adapters.camera import Camera  # noqa: E402
from opencloak.adapters.pose import PoseDetector  # noqa: E402
from opencloak.adapters.segmentation import PersonSegmenter  # noqa: E402
from opencloak.app.hud import draw_bodies, draw_debug, draw_hints  # noqa: E402
from opencloak.app.trace import ClapTrace  # noqa: E402
from opencloak.core.clap import ClapDetector, ClapMode  # noqa: E402
from opencloak.core.config import ClapConfig, Config  # noqa: E402
from opencloak.core.engine import Engine  # noqa: E402

WINDOW = "OpenCloak"
OUTPUT = Path("output")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="opencloak", description="Clap and turn invisible.")
    p.add_argument("--camera", type=int, default=0, help="camera index")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--no-mirror", action="store_true", help="don't flip the image")
    p.add_argument("--debug", action="store_true", help="start with the debug HUD on")
    p.add_argument(
        "--clap",
        choices=[m.value for m in ClapMode],
        default=ClapMode.SINGLE.value,
        help="single (default), double (clap twice, fewer accidents), off (keys only)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg, clap_cfg = Config(), ClapConfig()
    mode = ClapMode(args.clap)
    clapper = ClapDetector(mode, clap_cfg)
    pose = PoseDetector() if mode != ClapMode.OFF else None
    segmenter = PersonSegmenter()
    pool = ThreadPoolExecutor(max_workers=1)

    debug = args.debug
    fps = 0.0
    engine: Engine | None = None
    t0 = time.monotonic()
    last = t0
    # started with --debug: record palm gaps so thresholds can be tuned from real claps
    trace = ClapTrace(OUTPUT) if args.debug and pose else None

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
            ms = int((now - t0) * 1000)
            # pose runs alongside segmentation; MediaPipe releases the GIL (~40 vs 25 fps)
            pose_job = pool.submit(pose.detect, frame, ms) if pose else None
            prob = segmenter.person_prob(frame, ms)
            res = engine.step(frame, prob, now)
            bodies = pose_job.result() if pose_job else []

            # a clap toggles from the next frame on; one frame late is invisible to the eye
            for clap in clapper.update(now, bodies):
                engine.toggle()
                if debug:
                    print(f"clap  t={clap.t - t0:.2f}s  person={clap.person_id}")
                if trace:
                    trace.event(now - t0, clap.person_id, "clap")
            if clapper.last_rejected:
                if debug:
                    print(f"  not a clap: {clapper.last_rejected}")
                if trace:
                    trace.event(now - t0, None, clapper.last_rejected)
            clapper.last_rejected = None
            if trace:
                trace.frame(
                    now - t0,
                    {pid: (p.gap, p.side, p.height_diff) for pid, p in clapper.people.items()},
                )

            dt = now - last
            last = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1 / dt) if fps else 1 / dt

            view = res.frame.copy() if res.frame is frame else res.frame
            notice = (
                "Move around a bit to reveal the background"
                if res.coverage < cfg.low_coverage
                else None
            )
            draw_hints(view, res.invisible, mode != ClapMode.OFF, notice)
            if debug:
                draw_debug(view, fps, res.coverage, res.alpha, res.seen, [f"clap: {mode.value}"])
                tracked = [
                    (b, clapper.people[i].gap)
                    for b, i in zip(bodies, clapper.body_ids, strict=True)
                    if i is not None
                ]
                draw_bodies(
                    view, [b for b, _ in tracked], [g for _, g in tracked], clap_cfg.meet_max
                )
            cv2.imshow(WINDOW, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord(" "):
                engine.toggle()
                # in a trace, Space right after a clap attempt marks a missed clap
                if trace:
                    trace.event(time.monotonic() - t0, None, "space")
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

    pool.shutdown()
    if trace:
        trace.close()
        print(f"clap trace saved to {trace.path}")
    segmenter.close()
    if pose:
        pose.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
