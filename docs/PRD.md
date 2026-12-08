# OpenCloak — PRD

**Status:** Draft for review
**Type:** Fun pet project (Python + OpenCV + MediaPipe)
**Last updated:** 2026-12-07

---

## 1. Summary

OpenCloak is a real-time webcam effect: **snap your fingers and your whole body turns invisible.** The background behind you shows through, as if you were never there. Snap again to come back.

Unlike the classic "invisibility cloak" demos, it needs no colored cloth, no green screen and no "everyone step out of frame" setup step. The app learns the background on its own while people are in the shot, and uses person segmentation to find bodies.

The advanced mode supports multiple people: **only the person who snapped disappears**, and the others stay visible.

## 2. Goals

- **G1:** Whole-body invisibility from a webcam, using person segmentation (no cloth).
- **G2:** Triggered by a finger snap, detected from audio plus hand pose.
- **G3:** No setup step. The background is learned live while people are in frame.
- **G4:** Multi-person mode where only the snapper vanishes and stays invisible as they move.
- **G5:** Works anywhere with a fixed camera: rooms, offices, outdoors.
- **G6:** Runs in real time on a MacBook: ≥15 fps at 720p with the full pipeline, ≥25 fps for one person.

## 3. Non-goals

- A moving or handheld camera (would need per-frame alignment; out of scope).
- Removing shadows or reflections. A person's shadow on the wall stays visible.
- Perfect results with dynamic backgrounds (TVs, crowds, trees in wind).
- Mobile apps.
- Virtual-camera output (using the effect in Zoom/Meet). Decided: not doing this.
- Groups larger than about 3 people.

## 4. User experience

### Main flow

1. The user launches OpenCloak with the laptop or camera on a stable surface: by running the `opencloak` command, or (M4) by double-clicking `OpenCloak.app`.
2. A window opens with the live feed. Two small, always-visible hint labels sit in the corners:
   - **bottom-left:** "Snap or press Space to vanish"
   - **bottom-right:** "R: reset background"
3. If background coverage is low, a short hint appears: *"Move around a bit to reveal the background."* (The detailed HUD with coverage %, fps and masks is debug-only; see `D`.)
4. A person **snaps**. After a short shimmer or fade (about 300 ms), their body disappears and the background shows through.
5. The invisible person can walk around and stays invisible. Anything they uncover makes the background more complete.
6. The person **snaps again** and fades back in.

### Controls (keyboard fallbacks)

| Key | Action |
|---|---|
| `Space` | Toggle invisibility (debug/fallback for the snap) |
| `M` | Switch mode: single body / per-person |
| `R` | Reset the learned background |
| `D` | Debug HUD (coverage %, masks, skeletons, coverage map, fps). Off by default |
| `S` | Save a screenshot |
| `V` | Start/stop recording to MP4/GIF |
| `Q` / `Esc` | Quit |

### Modes

- **Single body (default):** all detected people turn invisible together. Simple and robust.
- **Per-person (opt-in, M3):** only the person whose hand made the snap turns invisible. Each person toggles separately. Enabled with `M` or a flag.

## 5. Technical design

### 5.1 Pipeline

```
camera frame
   │
   ├──► Person segmentation ──► person masks (one per person in M3)
   │
   ├──► Hand landmarks ─┐
   │                    ├──► Snap detector ──► "person X snapped"
   ├──► Audio stream ───┘
   │
   ├──► Background model (update only pixels with no person on them)
   │
   └──► Compositor: frame + background + invisible masks ──► output
```

### 5.2 Person segmentation

- **Single-body mode:** MediaPipe Selfie Segmentation (fast, one combined mask).
- **Per-person mode:** MediaPipe Pose Landmarker with `num_poses=3` and `output_segmentation_masks=True`. This gives one skeleton and one mask per person.
  - Alternative if its quality falls short: YOLOv8n-seg via `ultralytics` (person class only, runs on MPS).
- **Mask cleanup:** threshold, expand the mask by about 8–12 px to cover the outline segmentation misses (prevents halos), then soften the edges with a Gaussian blur for alpha blending.

### 5.3 Background model (no clean plate)

The key idea is to **learn the background only where nobody is standing.**

- Keep per pixel: `background` (float image), `seen` (bool), and `last_seen` (timestamp or count).
- Each frame, for pixels outside **every** person's expanded mask:
  - On the first sighting: `background = frame`, `seen = True`.
  - After that: an exponential moving average, `background = (1-α)·background + α·frame` with α ≈ 0.05. This follows slow lighting changes while rejecting noise.
- **Coverage %** is the share of `seen` pixels, shown in the HUD.
- While someone is invisible, learning continues around them, so walking reveals more of the scene.
- `R` resets everything (e.g. after moving the camera).

**Why not a plain median of the first N frames?** A person standing still covers the same pixels in most of those frames, so they would get baked into the background. Skipping masked pixels avoids that.

### 5.4 Filling unseen spots

Some pixels may never have been seen, like the area behind someone who hasn't moved.

Two-stage fill, so the snap never waits on the slow model:

1. **Instant:** `cv2.inpaint` (Telea) on the unseen region, ready the moment someone snaps. Fast, slightly smeary.
2. **Upgrade:** LaMa inpainting runs **in the background** on the stored background image (not on every frame). When it finishes, its result fades in over the quick fill. Expected cost is about 0.3–1 s on Apple Silicon.

Rules:
- Skip LaMa when the gap is tiny (e.g. < 1% of the frame); the quick fill is good enough there.
- Re-run LaMa only when the unseen region has changed meaningfully since the last run.
- If LaMa is unavailable or too slow, the quick fill simply stays. The effect never breaks.
- The fill is stored as a separate layer. Real observed pixels always take priority as they come in.

### 5.5 Snap detection

A snap counts only when **audio and hand pose agree**:

1. **Audio onset (when):** using `sounddevice` at 44.1 kHz in about 10 ms blocks, look for a sharp energy spike concentrated around 2–5 kHz with a fast decay (< 50 ms). Thresholds adapt to the room's noise level.
2. **Hand motion (who):** MediaPipe Hand Landmarker tracks up to 6 hands. Each hand keeps a short history of the thumb-tip to middle-finger-tip distance (normalized by hand size). A snap looks like a **pinch (distance small) followed by a fast release** within the window.
3. **Match:** if an audio onset falls within ±200 ms of a pinch-release on a hand, it's a snap by that hand.
4. **Cooldown:** ignore new snaps from the same person for 1 s to prevent double toggles.

Fallbacks: config flags `--snap=audio` (audio only, toggles everyone in single mode) and `--snap=hand` (vision only, for noisy rooms). `Space` always works.

### 5.6 Matching the snapper to a person (per-person mode)

- Match the snapping hand to a skeleton by the distance between the hand's wrist and that skeleton's left or right wrist. Pick the nearest within a threshold.
- **Tracking:** give each person a stable ID and match them frame to frame by how much their masks overlap (with skeleton center distance as a tiebreak). This is enough for ≤3 people.
- Invisibility is stored **per track ID**, so the right person stays invisible as everyone moves.
- If a track is lost for < 1 s, keep its state (handles brief occlusion or leaving the frame edge).

### 5.7 Compositing

```
invisible = union of masks for invisible track IDs
visible   = union of masks for visible track IDs
alpha     = soften(invisible AND NOT visible) × transition_progress
out       = alpha · background_plate + (1 − alpha) · frame
```

- A visible person standing **in front of** an invisible person stays visible.
- Known limitation: a visible person **behind** the invisible person loses the blocked part of their body.
- **Transition:** alpha ramps over about 300 ms, with an optional shimmer (a slight sideways shift plus noise inside the mask edge).

### 5.8 Stack

| Concern | Choice |
|---|---|
| Language | Python 3.11+ |
| Video I/O, image ops | `opencv-python` |
| Segmentation, pose, hands | `mediapipe` (Tasks API) |
| Audio | `sounddevice`, `numpy` (FFT/band energy) |
| Optional per-person masks | `ultralytics` YOLOv8n-seg |
| Optional AI fill | LaMa (via `torch`, MPS) |
| Config | CLI flags + `config.toml` |
| Packaging | `pyproject.toml` with an `opencloak` command (`uv tool install .`); M4: PyInstaller `OpenCloak.app` |

**Delivery decision:** desktop app in Python + OpenCV. A browser version is a possible future (§5.10), so the engine is kept free of anything a browser can't run.

### 5.9 Proposed layout

The code is split into a **pure engine** and **adapters**:

- **`core/`**: the engine. Takes frames, masks, hand points and audio events in; gives the output frame out. Depends only on `numpy` and `opencv`. No camera, window, MediaPipe, microphone or threads.
- **`adapters/`**: everything platform-specific. The camera, MediaPipe, microphone, LaMa and the window all live here and feed the engine.

```
opencloak/
  core/                  # pure engine: numpy + opencv only
    background.py        # background model, coverage, quick fill
    snap.py              # pinch-release + audio-onset fusion (works on numbers, not devices)
    tracking.py          # per-person IDs + invisibility state
    compositor.py        # blending, transitions, effects
    engine.py            # step(frame, masks, hands, audio_events, now) -> output frame
  adapters/
    camera.py            # cv2.VideoCapture + frame timing
    segmentation.py      # MediaPipe selfie / pose (YOLO optional)
    hands.py             # MediaPipe hand landmarks
    audio.py             # sounddevice stream -> onset events (own thread)
    lama.py              # LaMa background fill (own thread, optional)
  app/
    __main__.py          # desktop app: main loop, window, key handling
    hud.py               # corner hints + debug HUD
    record.py            # screenshot / video / GIF
tests/                   # core/ is unit-testable with recorded frames and masks
```

### 5.10 Future: running the same engine in a browser

Not planned for now, but the layout above keeps it possible:

- **Pyodide** runs Python in the browser and ships `numpy` and `opencv-python`, so `core/` could run there unchanged.
- MediaPipe's JavaScript version would replace the MediaPipe adapter, and the browser's microphone API would replace `sounddevice`. Both pass the same numbers into `engine.step`.
- A web page (e.g. Next.js) would only be the shell: camera, canvas and buttons.
- Caveats: Python in the browser is slower than native, so it would likely run at a lower resolution. LaMa would need a separate browser build (ONNX) or be skipped there.

## 6. Milestones

| # | Milestone | Done when |
|---|---|---|
| **M1** | Body invisibility, single mode | `Space` makes everyone invisible; background learned live; coverage HUD; inpaint fallback; ≥25 fps |
| **M2** | Snap trigger | Snapping toggles invisibility; < 1 false trigger per 5 min of normal talking/typing; ≥ 80% of deliberate snaps detected |
| **M3** | Per-person mode | 2–3 people in frame; only the snapper vanishes; stays correct while people walk past each other |
| **M4** | Polish (stretch) | Shimmer transition, LaMa fill at snap time, recording to MP4/GIF, config file, double-clickable `OpenCloak.app` |
| **Future** | Browser version | Same `core/` running via Pyodide behind a web page (§5.10). Not scheduled |

## 7. Success metrics (informal)

- Invisible people look convincing at a glance on a typical indoor scene (no obvious halo, few holes).
- Background coverage reaches ≥ 90% within 10 s of normal movement.
- Snap → visible effect starts within 300 ms.
- Friends say "whoa" at least once.

## 8. Risks and open questions

| Risk | Mitigation |
|---|---|
| Segmentation misses hair or hands, or flickers | Expand + soften the mask; smooth the mask over a few frames |
| Snap detection unreliable (webcam blur at 30 fps, noisy rooms) | Fuse audio + hand; adaptive thresholds; `Space` fallback; tunable via config |
| Pose Landmarker per-person masks too rough | Swap in YOLOv8-seg behind the same mask interface |
| Performance with pose + hands + audio + segmentation | Run hands at half resolution / every other frame; audio on its own thread; measure early in M1 |
| Auto exposure / white balance shifts make the background mismatch | Background keeps updating (EMA); option to lock exposure where the camera supports it |
| Shadows stay visible | Accepted limitation (documented) |
| Camera bumped | `R` to reset; future: detect global motion and auto-reset |

**Decisions from review (2026-12-07):**

- Single-body mode is the default; per-person mode is opt-in.
- LaMa is in, for resilience, as a background upgrade over the instant fill (§5.4).
- The detailed HUD is debug-only; the corner hints are always shown.
- No virtual-camera output.
- Delivery is a Python + OpenCV desktop app. The engine is kept browser-portable for a possible later web version (§5.10).
