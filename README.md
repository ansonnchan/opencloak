# OpenCloak

Snap your fingers and your whole body turns invisible. No cloth or green screen, just a webcam.

Work in progress. See the [PRD](docs/PRD.md) for the plan.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and a webcam on a stable surface.

```bash
uv run opencloak
```

The first run downloads the segmentation model (a few MB). On macOS, allow camera access for your terminal when asked.

Move around for a few seconds so it can learn the background, then:

| Key | Action |
|---|---|
| `Space` | Vanish / reappear |
| `R` | Reset the learned background (e.g. after moving the camera) |
| `D` | Debug HUD (fps, background coverage, masks) |
| `S` | Save a screenshot to `output/` |
| `Q` / `Esc` | Quit |

## Develop

```bash
uv run pytest
uv run ruff format . && uv run ruff check .
```
