import csv
import time
from pathlib import Path


class ClapTrace:
    """Writes each person's palm gap, side and height diff per frame, plus clap/reject events,
    to a CSV for tuning."""

    def __init__(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / f"clap-trace-{time.strftime('%Y%m%d-%H%M%S')}.csv"
        self._file = self.path.open("w", newline="")
        self._csv = csv.writer(self._file)
        self._csv.writerow(["t", "person", "gap", "side", "height_diff", "event"])

    def frame(self, t: float, hands: dict[int, tuple[float, float, float]]) -> None:
        """hands: person id -> (gap, side, height diff), all in shoulder widths."""
        for pid, (gap, side, dy) in hands.items():
            self._csv.writerow([f"{t:.3f}", pid, f"{gap:.3f}", f"{side:.3f}", f"{dy:.3f}", ""])

    def event(self, t: float, person: int | None, what: str) -> None:
        self._csv.writerow([f"{t:.3f}", "" if person is None else person, "", "", "", what])

    def close(self) -> None:
        self._file.close()
