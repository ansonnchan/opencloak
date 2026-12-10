import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# quiet MediaPipe's native startup logs; must be set before it's imported
os.environ.setdefault("GLOG_minloglevel", "2")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from opencloak.adapters.camera import Camera  # noqa: E402
from opencloak.adapters.pose import PoseDetector  # noqa: E402
from opencloak.adapters.segmentation import PersonSegmenter  # noqa: E402
from opencloak.app.hud import (  # noqa: E402
    draw_bodies,
    draw_capture,
    draw_debug,
    draw_hints,
    draw_recording,
)
from opencloak.app.paths import save_folders  # noqa: E402
from opencloak.app.record import Recorder  # noqa: E402
from opencloak.app.settings import ConfigError, find_config, load_config  # noqa: E402
from opencloak.app.trace import ClapTrace  # noqa: E402
from opencloak.core.capture import Phase, StartCapture  # noqa: E402
from opencloak.core.clap import ClapDetector, ClapMode  # noqa: E402
from opencloak.core.engine import Engine  # noqa: E402
from opencloak.core.hands import HandMotion  # noqa: E402
from opencloak.core.mask import arm_mask, body_masks  # noqa: E402
from opencloak.core.motion import MotionMeter  # noqa: E402
from opencloak.core.tracking import PersonTracker  # noqa: E402

WINDOW = "OpenCloak"
RECORDINGS, OUTPUT = save_folders()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="opencloak", description="Clap and turn invisible.")
    p.add_argument("--camera", type=int, default=0, help="camera index")
    p.add_argument(
        "--config",
        type=Path,
        help="TOML settings file (default: ./config.local.toml or ~/.config/opencloak/config.toml)",
    )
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
    p.add_argument(
        "--per-person",
        action="store_true",
        help="only the person who claps vanishes (toggle with M)",
    )
    p.add_argument(
        "--no-capture",
        action="store_true",
        help="skip the start-up countdown; learn the background only as you move",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    try:
        path = find_config(args.config)
        cfg, clap_cfg = load_config(path)
    except ConfigError as e:
        raise SystemExit(f"opencloak: {e}") from None
    if path:
        print(f"settings from {path}")
    mode = ClapMode(args.clap)
    clapper = ClapDetector(mode, clap_cfg)
    # always on: per-person mode needs it for masks even with claps off
    pose = PoseDetector()
    tracker = PersonTracker(cfg.track_timeout_s)
    segmenter = PersonSegmenter(cfg.multiclass, cfg)
    pool = ThreadPoolExecutor(max_workers=1)

    debug = args.debug
    per_person = args.per_person
    fps = 0.0
    engine: Engine | None = None
    arms_on = cfg.arms
    last_bodies: list = []
    hand_motion = HandMotion(cfg.hand_fast_speed, cfg.hand_fast_hold_s, cfg.arm_min_visibility)
    last_hands: list = []

    def arms_of(bodies: list, shape: tuple[int, int], hands: list):
        if not arms_on:
            return None
        return arm_mask(
            bodies,
            shape,
            cfg.arm_width,
            cfg.arm_hand,
            cfg.arm_min_visibility,
            hands,
            cfg.arm_hand_slow,
        )

    def pose_mask(bodies: list, shape: tuple[int, int], hands: list):
        # everyone mode: the pose model's body masks catch legs and arms the segmenter drops
        bodies_m = body_masks(bodies, shape, cfg.mask_threshold)
        arms = arms_of(bodies, shape, hands)
        return bodies_m if arms is None else bodies_m | arms

    t0 = time.monotonic()
    last = t0
    # started with --debug: record palm gaps so thresholds can be tuned from real claps
    trace = ClapTrace(OUTPUT) if args.debug else None
    capture = StartCapture(t0, cfg)
    motion = MotionMeter(cfg)
    if args.no_capture:
        capture.skip(t0)
    recorder = Recorder(RECORDINGS, cfg.record_fps, cfg.gif_width, cfg.gif_fps, cfg.gif_max_s)

    try:
        with Camera(args.camera, args.width, args.height, mirror=not args.no_mirror) as cam:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            lost: float | None = None
            while True:
                frame = cam.read()
                if frame is None:
                    # sleep/wake or a USB blip; give the camera a moment instead of quitting
                    t = time.monotonic()
                    lost = lost or t
                    if t - lost > cfg.camera_lost_s:
                        print("camera stopped sending frames")
                        break
                    cam.reopen()
                    if cv2.waitKey(200) & 0xFF in (ord("q"), 27):
                        break
                    continue
                lost = None
                # the camera may not honor the requested size, so size the engine from a real frame
                if engine is None or engine.background.h != frame.shape[0]:
                    engine = Engine(frame.shape[:2], cfg)

                now = time.monotonic()
                ms = int((now - t0) * 1000)
                # pose runs alongside segmentation (and the engine, when it can); MediaPipe
                # releases the GIL
                pose_job = pool.submit(pose.detect, frame, ms)
                prob = segmenter.person_prob(frame, ms)
                res = None
                if not per_person:
                    # everyone mode doesn't need this frame's pose to draw it (~40 vs ~30 fps)
                    # this frame's pose isn't in yet; last frame's is ~33 ms old, inside the band
                    res = engine.step(
                        frame,
                        prob,
                        now,
                        arms=pose_mask(last_bodies, frame.shape[:2], last_hands),
                        hands=last_hands,
                        held=segmenter.held,
                    )
                bodies = [b for b in pose_job.result() if b.on_person(prob, cfg.mask_threshold)]
                last_bodies = bodies
                hands = hand_motion.update(now, bodies)
                last_hands = hands
                ids = tracker.update(now, bodies)

                # in everyone mode a clap shows from the next frame; 30 ms late is invisible
                claps = clapper.update(now, bodies, ids)
                if capture.phase is not Phase.DONE:
                    # walking out of frame can look like a clap; nothing to vanish into yet anyway
                    claps = []
                if per_person:
                    for clap in claps:
                        engine.toggle(clap.person_id)
                elif claps:
                    # everyone vanishes together; two people clapping at once is still one toggle
                    engine.toggle()
                for clap in claps:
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

                if res is None:
                    # per-person mode needs this frame's masks, so it waits for pose
                    people = {
                        i: b.mask for b, i in zip(bodies, ids, strict=True) if b.mask is not None
                    }
                    if arms_on:
                        # each person's arms go with their own mask, so the right person vanishes
                        for b, i in zip(bodies, ids, strict=True):
                            if i in people:
                                people[i] = np.maximum(
                                    people[i], arms_of([b], frame.shape[:2], hands)
                                )
                    arms = arms_of(bodies, frame.shape[:2], hands)
                    res = engine.step(
                        frame, prob, now, people, arms=arms, hands=hands, held=segmenter.held
                    )

                dt = now - last
                last = now
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1 / dt) if fps else 1 / dt

                # before any HUD is drawn on it
                recorder.add(res.frame, now)
                view = res.frame.copy() if res.frame is frame else res.frame
                phase = capture.phase
                if phase is not Phase.DONE:
                    # people via segmentation and pose; anything else moving (a pet) via frame diff
                    moved = motion.update(frame)
                    waiting_on = [
                        name
                        for name, on in (
                            ("person mask", res.person_frac > 0),
                            ("pose", bool(bodies)),
                            (f"motion {moved:.1%}", moved > cfg.motion_frac),
                        )
                        if on
                    ]
                    phase = capture.update(now, not waiting_on)
                if phase is Phase.WAITING:
                    hint = "capture starts once nobody's in view   (Space: skip)"
                    if debug and waiting_on:
                        # an empty room that won't start: says which check still sees something
                        hint += "   waiting on: " + ", ".join(waiting_on)
                    draw_capture(view, "Step out of the frame", hint)
                elif phase is Phase.COUNTDOWN:
                    draw_capture(
                        view,
                        f"Capturing background  {capture.seconds_left}",
                        "stay out of the frame   (Space: skip)",
                    )
                else:
                    if capture.just_done(now):
                        how = "clap" if mode != ClapMode.OFF else "press Space"
                        draw_capture(view, "Got it!", f"come back and {how} to vanish")
                    notice = (
                        "Move around a bit to reveal the background"
                        if res.coverage < cfg.low_coverage
                        else None
                    )
                    draw_hints(view, res.invisible, mode != ClapMode.OFF, notice, per_person)
                if debug:
                    bg = engine.background
                    draw_debug(
                        view,
                        fps,
                        res.coverage,
                        res.alpha,
                        res.seen,
                        [
                            f"clap: {mode.value}",
                            "held objects: " + ("on" if segmenter.multiclass else "off (no GPU)"),
                            "per-person" if per_person else "everyone",
                            f"exposure match: {'on' if bg.match_exposure else 'off'} (E)",
                            f"room diff: {'on' if engine.room_diff else 'off'} (H)",
                            f"pose arms: {'on' if arms_on else 'off'} (A)",
                            f"shadows hidden: {'on' if engine.shadows else 'off'} (O)",
                            f"grain: {'on' if engine.grain else 'off'} (G), noise {bg.noise:.1f}",
                        ],
                    )
                    gaps = [clapper.people[i].gap if i in clapper.people else None for i in ids]
                    draw_bodies(view, bodies, ids, gaps, res.invisible_ids, clap_cfg.meet_max)
                if recorder.recording:
                    draw_recording(view, now - recorder.started)
                cv2.imshow(WINDOW, view)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord(" ") and capture.phase is not Phase.DONE:
                    capture.skip(time.monotonic())
                elif key == ord(" "):
                    if per_person:
                        engine.toggle_people(ids)
                    else:
                        engine.toggle()
                    # in a trace, Space right after a clap attempt marks a missed clap
                    if trace:
                        trace.event(time.monotonic() - t0, None, "space")
                elif key == ord("r"):
                    engine.reset_background()
                    capture.restart(time.monotonic())
                    # everyone visible while capturing, so you can see you're still in view
                    engine.invisible = False
                    engine.invisible_ids.clear()
                elif key == ord("d"):
                    debug = not debug
                elif key == ord("a"):
                    arms_on = not arms_on
                elif key == ord("h"):
                    # hide what differs from the room next to you (fast hands, shadow); to compare
                    engine.room_diff = not engine.room_diff
                elif key == ord("g"):
                    engine.grain = not engine.grain
                elif key == ord("o"):
                    engine.shadows = not engine.shadows
                elif key == ord("e"):
                    # for comparing live; the tracker keeps running either way
                    engine.background.match_exposure = not engine.background.match_exposure
                elif key == ord("m"):
                    per_person = not per_person
                    # don't carry hidden people across modes; start each mode visible
                    engine.invisible = False
                    engine.invisible_ids.clear()
                elif key == ord("v"):
                    if recorder.recording:
                        recorder.stop()
                    else:
                        recorder.start(time.monotonic(), frame.shape[:2])
                elif key == ord("s"):
                    RECORDINGS.mkdir(parents=True, exist_ok=True)
                    path = RECORDINGS / f"opencloak-{time.strftime('%Y%m%d-%H%M%S')}.png"
                    cv2.imwrite(str(path), res.frame)
                    print(f"saved {path}")
                # closing the window with the mouse should quit too
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break

    finally:
        # also on a crash, so a recording in progress is still a playable file
        recorder.stop()
        recorder.wait()
        pool.shutdown()
        if trace:
            trace.close()
            print(f"clap trace saved to {trace.path}")
        segmenter.close()
        pose.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
