from dataclasses import dataclass

import numpy as np

# MediaPipe pose landmark indices
L_SHOULDER, R_SHOULDER = 11, 12
L_WRIST, R_WRIST = 15, 16
L_PINKY, R_PINKY = 17, 18
L_INDEX, R_INDEX = 19, 20
L_THUMB, R_THUMB = 21, 22
L_ELBOW, R_ELBOW = 13, 14
# shoulder -> elbow -> wrist, then wrist -> each finger point
L_ARM = [(L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST)] + [(L_WRIST, i) for i in (17, 19, 21)]
R_ARM = [(R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST)] + [(R_WRIST, i) for i in (18, 20, 22)]
L_HAND = [L_WRIST, L_PINKY, L_INDEX, L_THUMB]
R_HAND = [R_WRIST, R_PINKY, R_INDEX, R_THUMB]


@dataclass
class Body:
    """One person's pose: 33 landmarks in pixels, plus how sure the model is of each."""

    points: np.ndarray  # (33, 2)
    visibility: np.ndarray  # (33,)
    # this person's segmentation (HxW float, full frame), when the pose model provides it
    mask: np.ndarray | None = None

    @property
    def shoulder_mid(self) -> np.ndarray:
        return (self.points[L_SHOULDER] + self.points[R_SHOULDER]) / 2

    @property
    def shoulder_width(self) -> float:
        return float(np.linalg.norm(self.points[L_SHOULDER] - self.points[R_SHOULDER]))

    def palm(self, left: bool) -> np.ndarray:
        # wrist alone sits behind the palm; averaging with knuckles lands where hands touch
        idx = (L_WRIST, L_PINKY, L_INDEX) if left else (R_WRIST, R_PINKY, R_INDEX)
        return self.points[list(idx)].mean(axis=0)

    def hand_offsets(self) -> np.ndarray:
        """(16, 2): every left-hand point minus every right-hand point, in shoulder widths."""
        d = self.points[L_HAND][:, None] - self.points[R_HAND][None]
        return d.reshape(-1, 2) / max(self.shoulder_width, 1e-6)

    def hand_gap(self) -> float:
        """Distance between the closest parts of the two hands, in shoulder widths."""
        # palm centres sit inside the hands and stay ~0.1-0.4 apart even when touching
        return float(np.linalg.norm(self.hand_offsets(), axis=1).min())

    def hand_side(self) -> float:
        """Signed sideways offset of the left palm from the right, in shoulder widths.

        Its sign flips when the hands pass each other (crossing arms); palms that clap stop
        at contact and keep it.
        """
        dx = self.palm(True)[0] - self.palm(False)[0]
        return float(dx / max(self.shoulder_width, 1e-6))

    def hand_height_diff(self) -> float:
        """Vertical distance between the palms, in shoulder widths."""
        dy = abs(self.palm(True)[1] - self.palm(False)[1])
        return float(dy / max(self.shoulder_width, 1e-6))

    def on_person(self, person_prob: np.ndarray, threshold: float) -> bool:
        """Does the segmenter also see a person at this body's chest?"""
        # the pose model now and then finds a "person" in a bag or a chair; the segmenter
        # rarely does, so a body only counts if both agree
        h, w = person_prob.shape
        mid = self.shoulder_mid
        for down in (0.0, 0.5):  # neck, then mid-chest
            x = int(np.clip(mid[0], 0, w - 1))
            y = int(np.clip(mid[1] + down * self.shoulder_width, 0, h - 1))
            if person_prob[y, x] >= threshold:
                return True
        return False

    def shoulders_visible(self, min_visibility: float) -> bool:
        return bool(self.visibility[[L_SHOULDER, R_SHOULDER]].min() >= min_visibility)

    def hands_visible(self, min_visibility: float) -> bool:
        # off-screen hands still get landmarks, guessed and jittery; jitter can look like a clap
        return bool(self.visibility[[L_WRIST, R_WRIST]].min() >= min_visibility)
