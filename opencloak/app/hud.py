import cv2
import numpy as np

from opencloak.core.body import L_SHOULDER, R_SHOULDER, Body

FONT = cv2.FONT_HERSHEY_SIMPLEX
PAD = 16


def _text(img: np.ndarray, text: str, org: tuple[int, int], scale: float = 0.6) -> None:
    # outline via offset copies, not a thicker stroke: Hershey letter spacing grows with
    # thickness, so a thick outline drifts away from the text
    x, y = org
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1), (0, 2), (2, 0), (0, -2), (-2, 0)):
        cv2.putText(img, text, (x + dx, y + dy), FONT, scale, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, (255, 255, 255), 2, cv2.LINE_AA)


def _width(text: str, scale: float = 0.6) -> int:
    return cv2.getTextSize(text, FONT, scale, 2)[0][0]


def draw_hints(
    img: np.ndarray,
    invisible: bool,
    clap: bool,
    notice: str | None = None,
    per_person: bool = False,
) -> None:
    h, w = img.shape[:2]
    trigger = "Clap or Space" if clap else "Space"
    left = f"{trigger}: {'reappear' if invisible else 'vanish'}"
    if per_person:
        left += " (just you)" if clap else ""
    right = "R: reset background"
    _text(img, left, (PAD, h - PAD))
    _text(img, right, (w - PAD - _width(right), h - PAD))
    if notice:
        _text(img, notice, ((w - _width(notice)) // 2, h - PAD))


def draw_bodies(
    img: np.ndarray,
    bodies: list[Body],
    ids: list[int],
    gaps: list[float | None],
    hidden: set[int],
    meet_max: float,
) -> None:
    """Shoulders, person id, and the palm gap the clap detector is watching."""
    for b, pid, gap in zip(bodies, ids, gaps, strict=True):
        ls, rs = (tuple(int(v) for v in b.points[i]) for i in (L_SHOULDER, R_SHOULDER))
        cv2.line(img, ls, rs, (200, 200, 200), 2, cv2.LINE_AA)
        label = f"#{pid}" + (" hidden" if pid in hidden else "")
        _text(img, label, (min(ls[0], rs[0]), min(ls[1], rs[1]) - 12), 0.5)
        if gap is None:
            continue
        lp, rp = (tuple(int(v) for v in b.palm(left)) for left in (True, False))
        # green once the palms are close enough to count as touching
        color = (0, 220, 0) if gap <= meet_max else (0, 160, 255)
        cv2.line(img, lp, rp, color, 2, cv2.LINE_AA)
        for p in (lp, rp):
            cv2.circle(img, p, 9, color, -1, cv2.LINE_AA)
        mid = ((lp[0] + rp[0]) // 2 - 30, (lp[1] + rp[1]) // 2 - 14)
        _text(img, f"gap {gap:.2f}", mid, 0.5)


def _thumb(img: np.ndarray, view: np.ndarray, slot: int, label: str) -> None:
    h, w = img.shape[:2]
    tw, th = w // 5, h // 5
    small = cv2.resize(view, (tw, th), interpolation=cv2.INTER_NEAREST)
    if small.ndim == 2:
        small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    x, y = w - PAD - tw, PAD + slot * (th + PAD)
    img[y : y + th, x : x + tw] = small
    _text(img, label, (x + 6, y + 20), 0.5)


def draw_debug(
    img: np.ndarray,
    fps: float,
    coverage: float,
    alpha: np.ndarray | None,
    seen: np.ndarray,
    extra: list[str] = (),
) -> None:
    lines = [f"fps {fps:.0f}", f"background {coverage:.0%}"]
    for i, line in enumerate(lines):
        _text(img, line, (PAD, PAD + 20 + i * 26))
    for i, line in enumerate(extra):
        _text(img, line, (PAD, PAD + 20 + (len(lines) + i) * 26), 0.5)
    _thumb(img, seen.astype(np.uint8) * 255, 0, "seen")
    if alpha is not None:
        _thumb(img, (alpha * 255).astype(np.uint8), 1, "mask")


def draw_capture(img: np.ndarray, title: str, sub: str) -> None:
    h, w = img.shape[:2]
    # dim a band so the prompt reads over any room
    band = img[h // 2 - 70 : h // 2 + 50]
    band[:] = (band * 0.45).astype(np.uint8)
    big = 1.4
    _text(img, title, ((w - _width(title, big)) // 2, h // 2 - 10), big)
    _text(img, sub, ((w - _width(sub)) // 2, h // 2 + 30))


def draw_recording(img: np.ndarray, seconds: float) -> None:
    w = img.shape[1]
    label = f"REC {int(seconds) // 60}:{int(seconds) % 60:02d}"
    x = (w - _width(label) - 26) // 2
    cv2.circle(img, (x + 8, PAD + 14), 8, (0, 0, 230), -1, cv2.LINE_AA)
    _text(img, label, (x + 26, PAD + 20))
