# OpenCloak repo rules

Snap your fingers, your body goes invisible. Python + OpenCV + MediaPipe desktop app.
The plan and decisions live in [docs/PRD.md](docs/PRD.md). Read it before starting a milestone, and update it when a decision changes.

## Commits

- One scoped change per commit. Don't bundle unrelated changes; split them.
- Messages are short, informal, lowercase, no period. Examples:
  - `add mediapipe segmentation adapter`
  - `add unit tests for background model`
  - `fix halo around hair`
- No trailers: no `Co-Authored-By`, no "Generated with" lines, no body unless something really needs explaining.
- Only commit when asked. Never push unless asked.

## Code

- **Python 3.11+**, managed with `uv`. Format and lint with `ruff`. Tests with `pytest`.
- Type hints on public functions.
- Keep the split from PRD §5.9:
  - `core/` is the engine and imports only `numpy` and `opencv`. No camera, window, MediaPipe, microphone, threads or file I/O there.
  - `adapters/` holds platform stuff (camera, MediaPipe, audio, LaMa).
  - `app/` is the desktop shell (window, keys, HUD).
- Tunable numbers (thresholds, window sizes, alphas) go in one config, not scattered as magic numbers.

## Comments

- Brief. Explain **why**, not what. Only say what a block does when it's a key step that isn't obvious from the code.
- Good: `# median of 30 frames so a passing hand doesn't get baked in`, `# grow the mask ~10px; segmentation misses the outline`
- Bad: `# loop over pixels`, `# increment i`
- No docstring essays. One line is usually enough.

## Tests

- Unit-test `core/` with small synthetic frames and masks; no webcam needed.
- New `core/` logic comes with a test in the same commit or the next one.
- Don't commit test videos over a few MB; generate fixtures in code where possible.

## Don't commit

- Model weights (MediaPipe models, LaMa). They download on first run into `~/.cache/opencloak` (override with `OPENCLOAK_MODELS`).
- Recordings, screenshots and debug dumps (`output/`, gitignored).
- Secrets or local config (`config.local.toml`).
