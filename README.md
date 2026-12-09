<div align="center">

<img src="docs/assets/logo.png" alt="OpenCloak logo" width="144">

# OpenCloak

_now you see me, now you don't_

A real-time invisibility effect for your webcam. Clap, and your whole body disappears into the room behind you. Clap again to come back. No cloak, no green screen, no microphone.

![ci](https://img.shields.io/github/actions/workflow/status/ansonnchan/opencloak/ci.yml?branch=main&label=ci&labelColor=333)
![license](https://img.shields.io/badge/license-MIT-a78bfa?labelColor=333)

[Demo](#demo) · [Quickstart](#quickstart) · [Controls](#controls) · [How it works](#how-it-works) · [Usage](docs/usage.md)

</div>

---

## Demo

> **TODO:** demo GIF goes here (record one with `V`).

<!-- ![OpenCloak demo](docs/assets/demo.gif) -->

## Quickstart

Needs `uv` and a webcam on a stable surface.

```bash
uv run opencloak
```

1. **Step out of the frame.** Once nobody's in view and nothing moves, it captures the empty room for 3 seconds. `Space` skips this.
2. **Come back and clap.** Your hands need to actually touch, with your shoulders and hands in view. You fade out.
3. **Clap again** to reappear.

The first run downloads the MediaPipe models (a few MB) into `~/.cache/opencloak`. On macOS, allow camera access when asked.

## Controls

| Key | Action |
|---|---|
| `Space` | Vanish / reappear (same as a clap) |
| `V` | Start/stop recording |
| `Q` | Quit |

All keys, options and settings are in [docs/usage.md](docs/usage.md).

## How it works

```mermaid
flowchart LR
    cam[Webcam] --> seg[Selfie segmenter]
    cam --> pose[Pose landmarker]
    seg --> mask[Person mask]
    pose --> mask
    pose --> clap[Clap detector]
    mask --> bg[Background model]
    cam --> bg
    clap --> comp[Compositor]
    mask --> comp
    bg --> comp
    comp --> out[Window / recording]
```

The two MediaPipe models live in `adapters/`; everything from the mask on is the engine in `core/`, which only needs numpy and OpenCV. The clap detector is hand-written rules on the pose landmarks, not a trained model.

- **Who's a person:** MediaPipe's selfie segmenter outlines everyone, and its pose model adds a skeleton and rough mask per person. The pose catches arms and legs the segmenter drops.
- **What's behind you:** the empty room is captured at start-up, then kept up to date from every pixel nobody is standing on. It follows the camera's auto exposure and lighting, and leaves your shadow out.
- **The clap:** seen by the pose model, not heard. Both hands closing fast from apart until they touch, at the same height, without passing each other. Crossing arms, rubbing hands and waving don't count.
- **Vanishing:** your outline is grown a little and feathered, then the room is blended over it with a short shimmer. Fast-moving hands and your shadow next to you are hidden too.

Everything runs on your machine; no frames leave it. The full design and the decisions behind it are in the [PRD](docs/PRD.md).

## Future ideas

- **More gestures:** a double clap to switch modes or reset the room; both arms up to reveal everyone.
- **Effects:** a see-through ghost or a shimmer instead of full invisibility.
- **Browser version:** the same engine running in a web page.
- **Auto-recovery** when the camera gets bumped, instead of pressing `R`.
