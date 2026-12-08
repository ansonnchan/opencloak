# OpenCloak

Clap your hands and your whole body turns invisible. No cloth or green screen, just a webcam.

Work in progress. See the [PRD](docs/PRD.md) for the plan.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and a webcam on a stable surface.

```bash
uv run opencloak
```

The first run downloads the MediaPipe models (a few MB). On macOS, allow camera access for your terminal when asked.

When it starts, **step out of the frame**. Once nobody's in view and nothing's moving, it captures the room for 3 seconds (`Space` skips it). Then come back and **clap**: your hands need to actually touch, and keep your shoulders and hands in view. Or use the keys:

| Key | Action |
|---|---|
| `Space` | Vanish / reappear (same as a clap) |
| `R` | Reset the background and capture it again (e.g. after moving the camera) |
| `M` | Switch between everyone vanishing and per-person (only whoever claps) |
| `D` | Debug HUD (fps, background coverage, masks, person ids) |
| `E` | Exposure match on/off, to compare (shown in the debug HUD) |
| `H` | Room-difference mask on/off: hides fast hands, stray hair and your shadow next to you |
| `A` | Pose arm bands on/off: hides arms held out wide that the segmenter drops |
| `S` | Save a screenshot to `output/` |
| `Q` / `Esc` | Quit |

`--per-person` starts in per-person mode: with several people in frame, only whoever claps vanishes, and `Space` hides or reveals everyone. Up to 3 people.

`--no-capture` skips the start-up countdown; the background is then learned only as you move around, and spots it never saw are blurred.

`--clap double` needs two quick claps, if single claps trigger by accident. `--clap off` uses the keyboard only.

Claps not registering? Run with `--debug`: it draws a line between your palms with their gap (green once they count as touching) and prints why a near-clap was rejected.

## Develop

```bash
uv run pytest
uv run ruff format . && uv run ruff check .
```
