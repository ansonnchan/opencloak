import cv2
import numpy as np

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


def draw_hints(img: np.ndarray, invisible: bool, low_coverage: bool) -> None:
    h, w = img.shape[:2]
    left = "Space: reappear" if invisible else "Space: vanish"
    right = "R: reset background"
    _text(img, left, (PAD, h - PAD))
    _text(img, right, (w - PAD - _width(right), h - PAD))
    if low_coverage:
        hint = "Move around a bit to reveal the background"
        _text(img, hint, ((w - _width(hint)) // 2, h - PAD))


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
    img: np.ndarray, fps: float, coverage: float, alpha: np.ndarray | None, seen: np.ndarray
) -> None:
    for i, line in enumerate([f"fps {fps:.0f}", f"background {coverage:.0%}"]):
        _text(img, line, (PAD, PAD + 20 + i * 26))
    _thumb(img, seen.astype(np.uint8) * 255, 0, "seen")
    if alpha is not None:
        _thumb(img, (alpha * 255).astype(np.uint8), 1, "mask")
