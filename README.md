<div align="center">

<img src="docs/assets/logo.png" alt="OpenCloak logo" width="144">

# OpenCloak

### Clap your hands. Vanish.

A real-time invisibility effect for your webcam. Clap, and your whole body disappears into the room behind you. Clap again to come back. No cloak, no green screen, no microphone.

![python](https://img.shields.io/badge/python-3.11%E2%80%933.13-a78bfa?labelColor=333)
![platform](https://img.shields.io/badge/platform-macOS-a78bfa?labelColor=333)
![runs](https://img.shields.io/badge/runs-100%25%20on%20device-a78bfa?labelColor=333)

[Demo](#demo) · [Quickstart](#quickstart) · [Controls](#controls) · [How it works](#how-it-works)

</div>

---

## Demo

> **TODO:** demo GIF goes here (record one with `V`).

<!-- ![OpenCloak demo](docs/assets/demo.gif) -->

## Quickstart

Needs [uv](https://docs.astral.sh/uv/) and a webcam on a stable surface.

```bash
uv run opencloak
```

1. **Step out of the frame.** Once nobody's in view and nothing moves, it captures the empty room for 3 seconds. `Space` skips this.
2. **Come back and clap.** Your hands need to actually touch, with your shoulders and hands in view. You fade out.
3. **Clap again** to reappear.

The first run downloads the MediaPipe models (a few MB) into `~/.cache/opencloak`. On macOS, allow camera access when asked.

### Mac app

```bash
./scripts/build_app.sh
```

This builds `dist/OpenCloak.app`: drag it to Applications and double-click it. The first launch takes ~15 s while it sets up; after that it opens in under a second. Recordings and screenshots from the app go to `~/Movies/OpenCloak`, and if it can't start it shows why (details in `~/Library/Logs/OpenCloak.log`).

## Controls

| Key | Action |
|---|---|
| `Space` | Vanish / reappear (same as a clap) |
| `M` | Switch between everyone vanishing and per-person (only whoever claps) |
| `R` | Reset the background and capture it again (e.g. after moving the camera) |
| `V` | Start/stop recording: an MP4 plus a GIF of the first 15 s, in `recordings/` |
| `S` | Save a screenshot to `recordings/` |
| `D` | Debug HUD (fps, background coverage, masks, person ids) |
| `Q` / `Esc` | Quit |

<details>
<summary>Debug toggles, for comparing the masking tricks live</summary>

| Key | Toggle |
|---|---|
| `E` | Exposure match: keeps the room behind you in step with the camera's auto exposure |
| `H` | Room-difference mask: hides fast hands, stray hair and your shadow next to you |
| `A` | Pose arm bands: hides arms held out wide that the segmenter drops |
| `O` | Shadow hiding: hides your soft shadow and keeps it out of the learned room |
| `G` | Grain match: adds the camera's noise to the room behind you, so it doesn't look too clean |

</details>

### Options

| Flag | What it does |
|---|---|
| `--per-person` | Start in per-person mode: with up to 3 people in frame, only whoever claps vanishes |
| `--clap double` | Need two quick claps, if single claps trigger by accident. `--clap off` uses the keyboard only |
| `--no-capture` | Skip the start-up capture; the room is learned only as you move around |
| `--debug` | Start with the debug HUD, and log palm gaps to `output/` for tuning |
| `--camera N` | Use another camera |
| `--config PATH` | Load settings from a TOML file |

Claps not registering? Run with `--debug`: it draws a line between your palms with their gap (green once they count as touching) and prints why a near-clap was rejected.

### Settings

Copy [config.example.toml](config.example.toml) to `config.local.toml` (or `~/.config/opencloak/config.toml`) and uncomment what you want to change. Every setting in [opencloak/core/config.py](opencloak/core/config.py) works there.

## How it works

- **Who's a person:** MediaPipe's selfie segmenter outlines everyone, and its pose model adds a skeleton and rough mask per person. The pose catches arms and legs the segmenter drops.
- **What's behind you:** the empty room is captured at start-up, then kept up to date from every pixel nobody is standing on. It follows the camera's auto exposure and lighting, and leaves your shadow out.
- **The clap:** seen by the pose model, not heard. Both hands closing fast from apart until they touch, at the same height, without passing each other. Crossing arms, rubbing hands and waving don't count.
- **Vanishing:** your outline is grown a little and feathered, then the room is blended over it with a short shimmer. Fast-moving hands and your shadow next to you are hidden too.

Everything runs on your machine; no frames leave it. The full design and the decisions behind it are in the [PRD](docs/PRD.md).

## Develop

```bash
uv run pytest
uv run ruff format . && uv run ruff check .
```
