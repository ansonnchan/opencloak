# Using OpenCloak

## All keys

| Key | Action |
|---|---|
| `Space` | Vanish / reappear (same as a clap) |
| `M` | Switch between everyone vanishing and per-person (only whoever claps) |
| `R` | Reset the background and capture it again (e.g. after moving the camera) |
| `V` | Start/stop recording: an MP4 plus a GIF of the first 15 s, in `recordings/` |
| `S` | Save a screenshot to `recordings/` |
| `D` | Debug HUD (fps, background coverage, masks, person ids) |
| `Q` / `Esc` | Quit |

Debug toggles, for comparing the masking tricks live:

| Key | Toggle |
|---|---|
| `E` | Exposure match: keeps the room behind you in step with the camera's auto exposure |
| `H` | Room-difference mask: hides fast hands, stray hair and your shadow next to you |
| `A` | Pose arm bands: hides arms held out wide that the segmenter drops |
| `O` | Shadow hiding: hides your soft shadow and keeps it out of the learned room |
| `G` | Grain match: adds the camera's noise to the room behind you, so it doesn't look too clean |

## Options

| Flag | What it does |
|---|---|
| `--per-person` | Start in per-person mode: with up to 3 people in frame, only whoever claps vanishes |
| `--clap double` | Need two quick claps, if single claps trigger by accident. `--clap off` uses the keyboard only |
| `--no-capture` | Skip the start-up capture; the room is learned only as you move around |
| `--debug` | Start with the debug HUD, and log palm gaps to `output/` for tuning |
| `--camera N` | Use another camera |
| `--config PATH` | Load settings from a TOML file |

Claps not registering? Run with `--debug`: it draws a line between your palms with their gap (green once they count as touching) and prints why a near-clap was rejected.

## Settings

Copy [config.example.toml](../config.example.toml) to `config.local.toml` (or `~/.config/opencloak/config.toml`) and uncomment what you want to change. Every setting in [opencloak/core/config.py](../opencloak/core/config.py) works there.

## Mac app

```bash
./scripts/build_app.sh
```

This builds `dist/OpenCloak.app`: drag it to Applications and double-click it. The first launch takes ~15 s while it sets up; after that it opens in under a second. Recordings and screenshots from the app go to `~/Movies/OpenCloak`. If it can't start, it shows why, with details in `~/Library/Logs/OpenCloak.log`.

## Develop

```bash
uv run pytest
uv run ruff format . && uv run ruff check .
```
