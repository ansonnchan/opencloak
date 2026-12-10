# OpenCloak — PRD

**Status:** Draft for review
**Type:** Fun pet project (Python + OpenCV + MediaPipe)
**Last updated:** 2026-12-07

---

## 1. Summary

OpenCloak is a real-time webcam effect: **clap your hands and your whole body turns invisible.** The background behind you shows through, as if you were never there. Clap again to come back.

Unlike the classic "invisibility cloak" demos, it needs no colored cloth and no green screen. It asks everyone to step out of frame for a moment at start-up so it sees the real room, but that step can be skipped: the app keeps learning the background on its own while people are in the shot, and uses person segmentation to find bodies.

The advanced mode supports multiple people: **only the person who clapped disappears**, and the others stay visible.

## 2. Goals

- **G1:** Whole-body invisibility from a webcam, using person segmentation (no cloth).
- **G2:** Triggered by a clap, detected from body pose (no microphone).
- **G3:** No setup step. The background is learned live while people are in frame.
- **G4:** Multi-person mode where only the clapper vanishes and stays invisible as they move.
- **G5:** Works anywhere with a fixed camera: rooms, offices, outdoors.
- **G6:** Runs in real time on a MacBook: ≥15 fps at 720p with the full pipeline, ≥25 fps for one person.

## 3. Non-goals

- A moving or handheld camera (would need per-frame alignment; out of scope).
- Removing reflections, or hard shadows far from the person. Soft, even shadows right next to them are hidden (§5.3).
- Perfect results with dynamic backgrounds (TVs, crowds, trees in wind).
- Mobile apps.
- Virtual-camera output (using the effect in Zoom/Meet). Decided: not doing this.
- Groups larger than about 3 people.

## 4. User experience

### Main flow

1. The user launches OpenCloak with the laptop or camera on a stable surface: by running the `opencloak` command, or (M4) by double-clicking `OpenCloak.app`.
2. A window opens with the live feed and a short capture prompt (§5.3): *"Step out of the frame"* until nobody is in view and nothing moves, then *"Capturing background 3, 2, 1"*, then *"Got it! Come back and clap."* `Space` skips it; `--no-capture` turns it off.
3. After that, two small, always-visible hint labels sit in the corners:
   - **bottom-left:** "Clap or press Space to vanish"
   - **bottom-right:** "R: reset background"
4. If background coverage is low, a short hint appears: *"Move around a bit to reveal the background."* (The detailed HUD with coverage %, fps and masks is debug-only; see `D`.)
5. A person **claps**. After a short shimmer or fade (about 300 ms), their body disappears and the background shows through.
6. The invisible person can walk around and stays invisible. Anything they uncover makes the background more complete.
7. The person **claps again** and fades back in.

### Controls (keyboard fallbacks)

| Key | Action |
|---|---|
| `Space` | Toggle invisibility (fallback for the clap) |
| `M` | Switch mode: single body / per-person |
| `R` | Reset the learned background |
| `D` | Debug HUD (coverage %, masks, skeletons, coverage map, fps). Off by default |
| `S` | Save a screenshot |
| `V` | Start/stop recording: an MP4 plus a GIF of the first 15 s |
| `E` / `H` / `A` / `O` / `G` | Live toggles: exposure match, room-difference mask, pose arms, shadows, grain |
| `Q` / `Esc` | Quit |

### Modes

- **Single body (default):** all detected people turn invisible together. Simple and robust.
- **Per-person (opt-in, M3):** only the person who clapped turns invisible. Each person toggles separately. Enabled with `M` or a flag.

## 5. Technical design

### 5.1 Pipeline

```
camera frame
   │
   ├──► Person segmentation ──► person masks (one per person in M3)
   │
   ├──► Pose landmarks ──► Clap detector ──► "person X clapped"
   │
   ├──► Background model (update only pixels with no person on them)
   │
   └──► Compositor: frame + background + invisible masks ──► output
```

### 5.2 Person segmentation

- **Single-body mode:** MediaPipe's **multiclass** selfie segmenter (hair, body skin, face skin, clothes, others; 2026-12-10), on the GPU. Everything but background is the person, so worn things (headphones, glasses) vanish with you, but only blobs at least 2% hair or skin: to the model a chair is "clothes", and live one held up the start-up capture in an empty room. Before, the plain Selfie Segmentation model; it's still the fallback.
  - Why: the plain model counts anything held against you as you. Live, a bottle held still and away from the face was in its mask (the pose mask barely touched it, the room diff not at all). The multiclass model puts that bottle in "others", or calls a clear one background, and leaves hair, skin and clothes alone.
  - Held objects: an "others" blob that a **still** palm touches (within 0.3 shoulder widths of it; see the room-difference mask) is cut from the person mask, up to 1.5 shoulder widths from the palm, kept out of the hidden area even past the grown and feathered edge, and not learned. Only blobs the hand touches: "others" also covers headphones, and live, a hand holding a bottle by the face left the headphones floating while everything near the palm counted. Only still hands: a waved object is a smear anyway.
  - Cost: ~11 ms per 720p frame on a MacBook's GPU (plain model ~4 ms on the CPU). On the CPU it's ~120 ms, too slow, so without a GPU the app falls back to the plain model and held objects vanish again. The debug HUD says which. `multiclass = false` in the config forces the plain one.
  - Scope (2026-12-10): best effort, no further work. It holds for an object in a still, tracked hand. Known gaps, left as they are: an object waved around vanishes with the hand, and one held still while the hand is off-frame or untracked gets learned into the room, leaving a ghost once it moves. No real-time tool we found does better: Disappearing People (Jason Mayes, TensorFlow.js) hides everything in a 1.3× box around the person, and the only methods that keep held objects and shadows apart (Omnimatte and its follow-ups) work offline on recorded video.
- **Per-person mode:** MediaPipe Pose Landmarker with `num_poses=3` and `output_segmentation_masks=True` gives one skeleton and one rough mask per person.
  - The selfie mask has the tight outline but can't tell people apart, so each selfie pixel is given to the **nearest pose mask** (distance transforms at ¼ scale), within 40 px. Each person also keeps their own pose mask in case the selfie model missed them. Selfie pixels no pose claims stay visible.
  - Alternative if its quality falls short: YOLOv8n-seg via `ultralytics` (person class only, runs on MPS).
- **Mask cleanup:** threshold, expand the mask by about 8–12 px to cover the outline segmentation misses (prevents halos), then soften the edges with a Gaussian blur for alpha blending.
- **Pose bodies must agree with the segmenter.** The pose model now and then finds a "person" in a bag or a chair (seen live: a body with shoulders and a palm gap on a desk bag, in an empty room). A pose body only counts if the selfie segmenter's person probability is ≥ 0.5 at its neck or mid-chest; on that desk it peaked at 0.29. Filtered bodies get no arm bands, can't clap, and don't block the start-up capture. Trade-off: someone the segmenter misses entirely (far away, mostly off-frame) can't clap either.
- **Pose arm bands:** the selfie segmenter is tuned for head-and-shoulders framing and drops arms held out wide. Held still, those arms were then learned into the room.
  - Every arm segment the pose model is sure about (visibility ≥ 0.5) is drawn as a band 0.35 shoulder widths thick: shoulder → elbow → wrist → each finger point, plus a disc of radius 0.3 around each palm.
  - A **slow hand** (under 2 shoulder widths/s, see the room-difference mask below) gets only a 0.12 disc and no finger bands. The segmenter sees a still hand, and the bigger disc hid whatever it held.
  - The bands join the person mask, so they're hidden and never learned.
  - Everyone mode uses the previous frame's pose (~33 ms old, within the band), so the engine still doesn't wait for pose. Per-person mode uses the current pose, and each person's arms go into their own mask.
  - `A` toggles it live. Cost 0.16 ms/frame for 3 people.
- **Pose body masks in everyone mode too:** the same framing problem drops legs (full-body shots) and arms resting at the sides, and after ~0.3 s still they were learned into the room and stayed visible while the person vanished. The pose model's own per-person masks (> 0.5) join the person mask in everyone mode, from the previous frame like the arm bands. They were already computed every frame for per-person mode, so this costs only the union. Added 2026-12-08; not yet checked live whether the segmenter really drops legs on a real setup.
- **Room-difference mask (everyone mode, while invisible):** the segmenter misses fast hands (a motion-blurred smear doesn't look like a person, worse at 15 fps in dim light), stray hair, and the mask lagging. With the room captured and exposure-matched, anything next to the person that clearly differs from it is almost certainly them.
  - At ¼ scale: strongest-channel difference from the background > 30 (median-filtered against sensor noise), only where the room was actually seen, within 60 px of the mask, or 250 px of a fast-moving hand.
  - **Held objects stay visible** (2026-12-10). It used to reach 250 px all around, so anything held (a bottle) differed from the room, touched the hand, and vanished with the person. Now palm speeds from the pose model (previous frame, in shoulder widths/s) decide: a palm moving at 2 or more, and for 0.3 s after, gets the full 250 px, since that's the smear. A slower palm blocks the room diff within 0.6 shoulder widths, since that's a hand holding something. A fast hand the pose model loses keeps its zone for 0.3 s. Something waved fast still vanishes while it moves. At 720p in a synthetic scene: a held bottle went from fully hidden to 12% (the grip), a waving hand's smear stayed fully hidden.
  - What's held is also never learned into the room: nothing within 1 shoulder width of a palm is learned. Held still for ~0.7 s it otherwise became part of the room, and left a ghost of itself once moved.
  - Kept only if **connected** to the mask, bridging gaps up to 24 px (a blurred edge can fade under the threshold where it meets the arm). A pet or a bag across the room stays visible.
  - Cells the body touches count as body, so the outline itself isn't grown.
  - A **lighting change doesn't count**: every channel scaled alike (within 0.1 of each other) by at most ±25%. Without this, any leftover exposure mismatch made the wall around the person "different", and the hidden area grew from 1.29× to 1.88× the person, showing a stale patch of room. Skin or a sleeve on a wall shifts colour unevenly, or by far more, so it still counts.
  - Learning ignores it: if the room really changed next to you, it's learned rather than hidden forever.
  - Staged test on a room frame: a moving blurred hand next to the body went from 89 to 3.6 mean difference from the empty room. A bag across the room was untouched (111 → 111).
  - Not yet per-person: there it could grab someone standing next to you.
  - `H` toggles it live. Cost ~2 ms/frame while invisible.

### 5.3 Background model (start-up capture, then live learning)

The key idea is to **learn the background only where nobody is standing.**

- Keep per pixel: `background` (float image), `seen` (bool), and `last_seen` (timestamp or count).
- Each frame, for pixels outside **every** person's expanded mask:
  - On the first sighting: `background = frame`, `seen = True`.
  - After that: an exponential moving average, `background = (1-α)·background + α·frame` with α ≈ 0.05. This follows slow lighting changes while rejecting noise.
  - Only pixels that **held still** since the last frame (no channel changed by more than 25) count as clear. Otherwise a blurred hand the segmenter missed, or a pet, would smear into the room; a bag that really moved is still, so it's learned.
  - **Wider margin once the room is known** (2026-12-10). While coverage is under 85%, learning goes right up to 20 px from the person, so walking reveals the room. After that (normally right after the start-up capture) nothing within 150 px of them is learned: there the room is lit by them (a soft shadow too faint for the shadow rule, light bouncing off them, the camera's local tone mapping), and learning it left darker or lighter silhouettes of where they'd stood. In simulation a 6% soft shadow came back 10 levels dark; now 0.5. The exposure is still measured outside the narrow margin. Cost: a bag moved right next to you is learned only once you step away.
  - **Fill matched to the wall around them** (2026-12-10). The room in that margin stays as it was first learned, while the camera keeps re-toning. Live it ended 13% darker than the wall around the person, out to ~160 px, so the invisible person showed as a grey silhouette. Now the fill is scaled to the live room in a ring 60–100 px beyond the grown person (past where their shadow is hidden), at 1/8 scale, carried inward with push-pull. Only changes that scale every channel alike by at most 25% count, so a moved object isn't taken for light. The ring stops at 100 px because people move and the outer part is half re-learned: a ring to 160 px matched only halfway. On the recorded frames the fill at the body edge went from 0.87 to 0.98 of the live wall. ~5 ms per frame at 720p.
- **On time, not frames** (2026-12-10). The 10 clear frames and α ≈ 0.05 are per frame at 30 fps; the engine scales both by the measured frame time (smoothed, one stall capped at 0.2 s). At 15 fps a pixel used to need 0.67 s clear instead of 0.33, and the room followed the light half as fast. The exposure stamps average at the same scaled rate. The mask history stays 3 frames: at low fps that covers more time, which hides the bigger jumps.
- **Coverage %** is the share of `seen` pixels, shown in the HUD.
- While someone is invisible, learning continues around them, so walking reveals more of the scene.
- `R` resets everything (e.g. after moving the camera).

**Why not a plain median of the first N frames?** A person standing still covers the same pixels in most of those frames, so they would get baked into the background. Skipping masked pixels avoids that.

**Exposure match.** When someone sits down, the camera's auto exposure and white balance adjust to them, often brightening for dark clothes. Around them, the background re-learns within a second, but the patch hidden behind them keeps the old exposure, so their outline shows as a slightly different-toned area.

- Each frame is compared with a **reference frame up to 1 s old**: the median ratio over pixels with no person (in either frame) and not clipped is the camera's change since then, per colour channel. Every 30 frames the current frame becomes the new reference.
  - Frames are shrunk as floats, so averaging keeps fractions of a level.
  - First version (frame to frame, rounded to whole levels) got this wrong live: a slow auto-exposure change moves a pixel less than one level per frame, the rounding errors piled up, and it estimated +31% for a real +18%. Your outline showed as a grey ghost with a light ring. In simulation the new version estimates 1.177 for a real 1.18.
- **The room is stored exposure-normalised** (2026-12-10): each frame is divided by the camera's level before it's learned, so every pixel carries its own exposure exactly, and the plate is the stored room × the current level. It used to store raw pixels plus the level each ⅛-scale cell was learned at; along the edge between patches learned at different times, a cell's one level was wrong for half its pixels, and the plate showed a band of 8 px blocks (in simulation: up to 37 levels off; now noise, ≤ 4).
- Each ⅛-scale cell still remembers the level it was learned at, only to cap the correction at ±25%, so a bad estimate stays a small error; within the cap it changes nothing. The correction is applied only when drawn, so it can't feed back into learning. With exposure match off, the room shows at the start-up exposure.
- It's on by default; `E` toggles it live to compare. Cost ~2.6 ms/frame at 720p (worst case, mostly the median); no drift over 600 noisy frames.
- **Learning pauses while the exposure can't be told** (2026-12-10). It's measured only on unclipped pixels, and in a white room the camera brightening for someone in dark clothes clips the wall; with under 10% of the room usable, the level froze. Pixels learned meanwhile carried the old level, and later showed as lighter silhouettes of where you'd been (in simulation, the room behind you was 21 levels too bright). Now nothing is learned on those frames, unless nothing is learned yet (a room clipped from the start still gets captured). Only with exposure match on.
- Limit: it's one correction per channel for the whole scene. Local light changes (a lamp switching on next to you) aren't fixed.
- Rejected: comparing a ring of pixels around the person to the stored background. That ring is re-learned every frame, so it always matches and shows no difference.

**Shadows.** A person's shadow darkens the room next to them, every channel by about the same ratio. Two things handle it (on by default, `O` toggles both):

- **Not learned:** within 250 px of a person, a spot that's 8–70% darker than the learned room, with the channels' ratios within 0.15 of each other and at least 10 levels down, isn't learned. Compared against the room at the current exposure, or a camera-wide dimming would read as shadow everywhere. Done at ¼ scale; ~3 ms/frame.
- **Hidden:** while someone is invisible, the room-difference mask (below) also takes shadow-like darkening, even under its usual level of 30. A soft shadow on a white wall is only ~20 levels.
  - Only within the room diff's own reach: 60 px of the body, or 250 px of a fast hand (2026-12-10). It used to take shadow-like darkening anywhere within 250 px. Live in a white room, the camera brightened the far wall less than the exposure estimate (local tone mapping), so the wall read as evenly darker than the room, was hidden as a "shadow", and showed a brighter stale patch of room over a large area.
- Limits: a hard, dark shadow (over 70% darker) reads as an object. A shadow cast far away (a low lamp) isn't connected to the person, so it stays. In a tiny frame, a shadow covering half the room fools the exposure tracker (its median); real shadows are a small share.

**Grain match.** The learned room is an average of many frames, so it's smoother than the live picture, and the hidden area shows as a clean patch.

- The background measures the live sensor noise: this frame minus the last one over still, learned pixels (÷√2, since that difference carries two frames' noise), every 8th pixel (shrinking would average the noise away), every 10 frames. MAD, not std, so edges and leftover motion don't count. (Until 2026-12-10 it was frame minus learned room; live, any mismatch with the room counted as noise, it read 2.5 to 9.7, and the hidden area came out visibly grainier than the wall around it.)
- Before blending, noise of that strength is added to the room where someone is hidden. It comes from a noise image made once (mostly shared across channels, slightly blurred like a webcam's), cropped at a random offset each frame. Capped at 8 levels; under 1 ms/frame. `G` toggles it.

**Start-up capture.** Nothing can show what's behind someone who never moved; models only guess (§5.4). So at start-up, and after `R`, the app asks everyone to step out:

- It waits, without a time limit, until the room is **empty and still**. "Empty" means no person in the segmentation mask and no pose body; both detect only people. "Still" means less than 0.3% of the frame changed since the last frame (small blurred greyscale frame difference), which also catches pets and anything else moving.
- Then a 3 s countdown captures the room. Anyone walking back in, or anything moving, sends it back to waiting.
- It isn't a separate clean-plate step: learning works as above the whole time, and the countdown only makes sure the room really was clear.
- `R` restarts it and makes everyone visible again, so nobody waits on the prompt while hidden and still in view.
- Claps are ignored meanwhile (walking out can look like one). `Space` skips it; `--no-capture` turns it off.
- Risk: a flickering light or a noisy camera in the dark could read as motion and keep it waiting; `Space` gets past that.
- In a simulated run, the countdown started the moment the person left, restarted when a cat-sized blob crossed, and finished 3 s after that.

### 5.4 Filling unseen spots

Some pixels may never have been seen, like the area behind someone who hasn't moved.

These get a push-pull fill: it blends the known pixels around the hole into a smooth gradient. It's instant, soft and blurry. (It replaced `cv2.inpaint`, which left streaks and a dark ring on large holes.) The fill is a separate layer, and real observed pixels always take priority as they come in.

**AI fill was tried and dropped (M4).** Models only guess, and a person-sized hole is too big to guess well:

- **MI-GAN** (28 MB) beat the blur on small test holes. On a real 25% hole it painted a face, or a strange clock-like object.
- **LaMa** (208 MB, 1.6 s on CPU) invented nothing, but filled the shape with a grey textured blob. That's barely better than the blur, at 7× the size and cost.
- OpenCV's exemplar inpainting (shift-map, FSR) looked worse than the blur: blocky or smeared.

The start-up capture (§5.3) fixes the cause instead: it shows the camera the real room. The MI-GAN integration is kept as a local patch in case small leftover holes turn out to be worth it.

### 5.5 Clap detection

Changed from the original snap design during M2: snaps were too small for a 30 fps webcam to see, so detection leaned on the microphone, which needed a very loud snap. A clap is a big, obvious motion that the camera alone can catch.

- **Input:** MediaPipe Pose Landmarker (lite). Per person: shoulders, plus four points per hand (wrist, pinky, index, thumb). Palm centre = mean of wrist, index and pinky knuckles, used for side and height. The **gap** is the distance between the closest points of the two hands.
- **Scale:** distances are in **shoulder widths**, so distance from the camera doesn't matter.
- A clap counts when **all** of these hold:
  1. The hands **touched**: gap ≤ 0.15 shoulder widths, about 5 cm. It can't be exactly 0, because the hand points sit inside the hand and jitter. (Until 2026-12-08 this was palm centres ≤ 0.45, which let hands stopping ~0.4 apart count; real traces showed claps firing at 0.35–0.42.)
  2. after the gap **shrank by ≥ 0.5** from its widest point in the last 0.4 s,
  3. **closing fast** (≥ 3 shoulder widths/s, timed from the *latest* widest point, since hands often pause before a clap),
  4. at the **same height** (palms ≤ 0.4 shoulder widths apart vertically; stacked forearms aren't a clap),
  5. and **didn't pass each other** in the next 0.15 s. The detector remembers which side each palm was on while apart; if that flips by more than 0.15 shoulder widths, the arms crossed. Palms that clap stop at contact. This adds ~0.15 s before the toggle, still inside the 300 ms target.
  - (First version required palms ≥ 1.0 apart beforehand; it missed natural claps, which start 0.5–0.8 apart.)
- Hands must separate again (≥ 0.6) before the same person can clap again; plus a 1 s global cooldown.
- **Rejected by design:** raising one hand (gap only grows), rubbing hands, steepling fingers or fidgeting (no big drop), slowly joining hands (too slow), crossing arms (palms pass each other), stacked forearms (different heights).
- **Tuning data:** with `--debug`, every frame's palm gap, side and height difference per person, plus clap/reject events, go to `output/clap-trace-*.csv`. Pressing `Space` right after a missed clap marks it in the trace.
- **Modes (`--clap`):** `single` (default), `double` (two claps within 0.7 s, for when single claps misfire), `off` (keys only). `Space` always works.
- Bodies whose shoulders the model isn't sure about (visibility < 0.5) are ignored.
- So are bodies whose **wrists** it isn't sure about (visibility < 0.5): hands off-screen or hidden still get guessed landmarks, and their jitter could read as a clap. Added 2026-12-08; check live that wrists stay above 0.5 while the hands touch, or claps will be missed.

### 5.6 Matching the clapper to a person (per-person mode)

- The pose model already gives one skeleton per person, so the clapper is simply the skeleton whose palms met. No hand-to-body matching needed.
- **Tracking:** `core/tracking.py` gives each person a stable ID, matched frame to frame by shoulder midpoint. Bodies are tracked even when their shoulders are unclear (they just can't clap), so an invisible person who turns sideways keeps their ID.
- Invisibility is stored **per track ID**, so the right person stays invisible as everyone moves.
- If a track is lost for < 1 s, it keeps its ID and state. After 5 s gone, its invisibility is forgotten.
- While an invisible person's pose is missing (< 1 s), the engine **holds their last pose mask**, and selfie pixels near it still go to them. Without this they flashed fully visible on every frame the pose model missed them.
- `Space` in per-person mode hides everyone present, or brings everyone back if they're all hidden.
- **Performance:** per-person mode waits for this frame's pose before drawing (masks must line up), ~26 fps vs ~40 fps in everyone mode on an M-series MacBook.

### 5.7 Compositing

```
invisible = union of masks for invisible track IDs
visible   = union of masks for visible track IDs
alpha     = soften(invisible AND NOT visible) × transition_progress
out       = alpha · background_plate + (1 − alpha) · frame
```

- A visible person standing **in front of** an invisible person stays visible.
- Known limitation: a visible person **behind** the invisible person loses the blocked part of their body.
- **Transition:** alpha ramps over about 300 ms, with a shimmer: a heat-haze ripple (two sideways sine waves rising at different speeds, slightly slanted) inside the mask, strongest halfway through the fade (`4p(1−p)`). 6 px at 720p; ~4 ms/frame, only during the fade.

### 5.8 Stack

| Concern | Choice |
|---|---|
| Language | Python 3.11+ |
| Video I/O, image ops | `opencv-python` |
| Segmentation, pose, hands | `mediapipe` (Tasks API) |
| Optional per-person masks | `ultralytics` YOLOv8n-seg |
| Config | CLI flags + a TOML file: `--config`, else `./config.local.toml`, else `~/.config/opencloak/config.toml`. `[engine]` and `[clap]` tables override the dataclass defaults; typos and wrong types are refused |
| Packaging | `pyproject.toml` with an `opencloak` command (`uv tool install .`); `scripts/build_app.sh` makes `OpenCloak.app` with PyInstaller (~250 MB). The app keeps matplotlib's font cache in `~/Library/Caches/OpenCloak` (PyInstaller's temp dir made every launch take ~15 s), logs to `~/Library/Logs/OpenCloak.log`, and shows an alert when it can't start (no camera access, no internet for the first model download) |

**Delivery decision:** desktop app in Python + OpenCV. A browser version is a possible future (§5.10), so the engine is kept free of anything a browser can't run.

### 5.9 Proposed layout

The code is split into a **pure engine** and **adapters**:

- **`core/`**: the engine. Takes frames, masks and body landmarks in; gives the output frame out. Depends only on `numpy` and `opencv`. No camera, window, MediaPipe or threads.
- **`adapters/`**: everything platform-specific. The camera, MediaPipe and the window all live here and feed the engine.

```
opencloak/
  core/                  # pure engine: numpy + opencv only
    background.py        # background model, coverage, quick fill
    body.py              # pose landmarks: shoulders, palms, hand gap
    clap.py              # clap detection + per-person tracking
    tracking.py          # per-person IDs + invisibility state
    compositor.py        # blending, transitions, effects
    mask.py              # blob filter, mask history
    engine.py            # step(frame, person_prob, now) -> output frame
    capture.py           # start-up "step out of frame" countdown
    motion.py            # is anything moving (for the capture)
    exposure.py          # camera auto-exposure tracking
  adapters/
    camera.py            # cv2.VideoCapture + frame timing
    segmentation.py      # MediaPipe selfie / pose (YOLO optional)
    pose.py              # MediaPipe pose landmarks -> Body
  app/
    __main__.py          # desktop app: main loop, window, key handling
    hud.py               # corner hints + debug HUD
    record.py            # MP4 + GIF recording
    settings.py          # TOML config file
packaging/               # PyInstaller spec for OpenCloak.app
tests/                   # core/ is unit-testable with recorded frames and masks
```

### 5.10 Future: running the same engine in a browser

Not planned for now, but the layout above keeps it possible:

- **Pyodide** runs Python in the browser and ships `numpy` and `opencv-python`, so `core/` could run there unchanged.
- MediaPipe's JavaScript version would replace the MediaPipe adapter. It passes the same numbers into `core/`.
- A web page (e.g. Next.js) would only be the shell: camera, canvas and buttons.
- Caveats: Python in the browser is slower than native, so it would likely run at a lower resolution.

### 5.11 Post-MVP: gestures

Ideas for giving gestures more meaning once the clap is solid. Not committed to.

- **Double clap = a second action**, e.g. reset the background, switch single/per-person mode, or cycle the effect (invisible → ghostly see-through → shimmer).
  - **Catch:** if a double clap means something else, a single clap must wait out the double-clap window (~0.7 s) before toggling, to be sure no second clap is coming. That adds lag to the main effect.
  - Ways around it: toggle immediately and let a quick second clap *undo* it and do the other action instead; or give the second action its own gesture.
- **Other gestures the pose model can already see:** both arms raised (reveal everyone), a wave (single person reappears), arms crossed (freeze the background).
- **Reliability ideas, if claps still misfire after tuning:** require the gap to bounce back open after contact (a real clap rebounds; joined hands stay together), or use both palm speed and wrist speed. A trained classifier was considered and skipped (§5.12).

### 5.12 Trained clap classifier: skipped

Decided 2026-12-08 not to build it. Learning what a clap looks like, instead of hand-tuning thresholds, would only make claps more reliable, and nothing shows the rules (§5.5) are failing yet.

- **No usable data.** The `--debug` traces save only palm gap, side and height, not raw landmarks. Their `clap` events are the detector's own guesses, and false triggers are never marked. Training would mean recording and labelling a few hundred examples, and the model would fit one person and one camera.
- **Nothing off the shelf fits.** NTU RGB+D has a skeleton "clapping" class, but in Kinect 3D joints and mostly continuous applause. Kinetics and HMDB clapping clips are raw video. Pretrained skeleton models (ST-GCN, PoseC3D) are too heavy for a numpy-only `core/`, and MediaPipe's gesture model has no clap.
- **Tune the rules instead** if claps misfire: require the hands to be visible, not just the shoulders, and add the rebound check (§5.11).
- **Revisit if** labelled traces show the tuned rules can't reach ≥ 95% of claps detected and < 1 false trigger per 10 min. The design would then be: rules as a cheap first gate, then a tiny logistic-regression or MLP final check over ~0.6 s of landmarks, with weights exported to `.npz`.

## 6. Milestones

| # | Milestone | Done when |
|---|---|---|
| **M1** | Body invisibility, single mode | `Space` makes everyone invisible; background learned live; coverage HUD; inpaint fallback; ≥25 fps |
| **M2** | Clap trigger | Clapping toggles invisibility; < 1 false trigger per 5 min of normal movement (raising hands, gesturing, typing); ≥ 90% of deliberate claps detected |
| **M3** | Per-person mode | 2–3 people in frame; only the clapper vanishes; stays correct while people walk past each other |
| **M4** | Polish (stretch) | Start-up background capture, shimmer transition, recording to MP4/GIF, config file, shadow handling, grain match, double-clickable `OpenCloak.app`. All built 2026-12-08 |
| **M5** | Gestures (post-MVP) | See §5.11. Not scheduled |
| **M6** | Trained clap classifier (post-MVP) | Skipped 2026-12-08; see §5.12 |
| **Future** | Browser version | Same `core/` running via Pyodide behind a web page (§5.10). Not scheduled |

## 7. Success metrics (informal)

- Invisible people look convincing at a glance on a typical indoor scene (no obvious halo, few holes).
- Background coverage reaches ≥ 90% within 10 s of normal movement.
- Clap → visible effect starts within 300 ms.
- Friends say "whoa" at least once.

## 8. Risks and open questions

| Risk | Mitigation |
|---|---|
| Segmentation misses hair or hands, or flickers | Expand + soften the mask; smooth the mask over a few frames |
| Clap detection misfires or misses (fast motion blur, dim light dropping the camera to 15 fps) | Speed + apart + meet rules; double-clap mode; debug view shows palm gap; `Space` fallback; tunable via config |
| Pose Landmarker per-person masks too rough | Swap in YOLOv8-seg behind the same mask interface |
| Performance with pose + segmentation | Pose runs at 640px in a parallel thread (MediaPipe releases the GIL); measured ~40 fps at 720p |
| Auto exposure / white balance shifts make the background mismatch | Background keeps updating (EMA); exposure match corrects the hidden patch (§5.3) |
| Shadows stay visible | Soft shadows next to the person are hidden and not learned (§5.3); hard or distant ones stay |
| Camera bumped | `R` to reset; future: detect global motion and auto-reset |
| Camera stops sending frames (sleep/wake, Continuity Camera handoff, USB blip) | Keep reopening it for up to 10 s (`camera_lost_s`) before quitting |
| App crashes mid-recording | The main loop's cleanup runs in a `finally`, so the MP4 is still closed and playable |

**Decisions from review (2026-12-07):**

- Single-body mode is the default; per-person mode is opt-in.
- ~~LaMa is in, as a background upgrade over the instant fill.~~ Dropped on 2026-12-08, see below.
- The detailed HUD is debug-only; the corner hints are always shown.
- No virtual-camera output.
- Trigger is a clap seen by the pose model, not a finger snap with audio (M2 testing: snaps needed to be very loud).
- Delivery is a Python + OpenCV desktop app. The engine is kept browser-portable for a possible later web version (§5.10).

**Decisions (2026-12-08):**

- A 3 s start-up capture ("step out of the frame"), skippable, replaces AI fill for never-seen spots. AI fill guesses and looked worse than the blur on big holes (§5.4). Supersedes the earlier "no step-out" idea.
- The start-up capture waits for an empty, still room (no people, nothing moving) before its 3 s countdown.
- A clap needs the hands to actually touch: closest hand points within 0.15 shoulder widths, not palm centres within 0.45.
- Exposure match first, then grain match, then shadow hiding, one at a time with a live toggle each. Shadow hiding must run after exposure match, or a camera-wide darkening reads as shadow everywhere.
- Room-difference mask goes before grain match: fast hands showing was the bigger problem. It may also cover moving shadows; still shadows get learned into the room after a couple of seconds, so a dedicated shadow fix is still on the list.
- The background learns only pixels that held still since the last frame.
- Arms come from the pose model too (bands along each confident arm segment), since the segmenter drops outstretched arms and the room-difference mask only reaches 250 px.
- A pose body counts only where the segmenter also sees a person at its chest; pose alone found people in a bag and a chair.
- Recording writes the output without the HUD, at a fixed 30 fps (frames repeated or skipped to keep real time), on a writer thread. H.264 (`avc1`) so it plays in QuickTime; `mp4v` if the OpenCV build lacks it. The GIF beside it is 480 px wide, 15 fps, first 15 s only (GIFs are ~1 MB/s). Recordings and screenshots go to `recordings/` at the repo root (gitignored), wherever you run from; debug dumps stay in `output/`. The `.app` and installed copies have no repo, so they use `~/Movies/OpenCloak`; it starts in `/` anyway.
- Shadow handling and grain match folded into M4, each with a live toggle. One shadow toggle covers both not learning and hiding.
- The `.app` waits up to 30 s for the camera: on first launch macOS refuses the open while its permission prompt is up. MediaPipe imports matplotlib, so it's bundled too; the first launch builds its font cache.
- Exposure is measured against a reference frame up to 1 s old, not frame to frame (rounding errors piled up live). The room-difference mask ignores lighting-like changes.
