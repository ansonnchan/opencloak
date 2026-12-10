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

https://github.com/user-attachments/assets/b0ac46e4-134a-4bd2-9826-bdac17484729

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

- **Who's a person:** MediaPipe's selfie segmenter outlines everyone, and its pose model adds a skeleton and rough mask per person. The pose catches arms and legs the segmenter drops.
- **What's behind you:** the empty room is captured at start-up, then kept up to date from every pixel nobody is standing on. It follows the camera's auto exposure and lighting, and leaves your shadow out.
- **The clap:** seen by the pose model, not heard. Both hands closing fast from apart until they touch, at the same height, without passing each other. Crossing arms, rubbing hands and waving don't count.
- **Vanishing:** your outline is grown a little and feathered, then the room is blended over it with a short shimmer. Fast-moving hands and your shadow next to you are hidden too.

Everything runs on your machine; no frames leave it. The full design and the decisions behind it are in the [PRD](docs/PRD.md).

## Future Improvements
- **More reliable invisibility:** Improve segmentation and background blending to eliminate occasional human-shaped flickers while invisible. 
- **Object handling:** Improve detection around held objects, which can currently disappear when they're close to or touching the body.
- **More gestures:** Add gestures such as double-clapping to switch modes or reset the background, and raising both arms to reveal everyone.
- **Visual effects:** Experiment with alternative effects, including a translucent ghost appearance or a more pronounced shimmer.
- **Browser support:** Bring the same real-time invisibility engine to the browser.
- **Camera recovery:** Automatically detect camera movement and recalibrate the background, rather than requiring users to press `R` manually.
