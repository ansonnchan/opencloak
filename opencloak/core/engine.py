from dataclasses import dataclass, field

import cv2
import numpy as np

from opencloak.core.background import BackgroundModel
from opencloak.core.compositor import Grain, blend, distance_to, grow, shimmer, soft_alpha
from opencloak.core.config import DEFAULT, Config
from opencloak.core.hands import Hand
from opencloak.core.mask import (
    MaskHistory,
    ShadowRule,
    drop_small_blobs,
    near_differences,
    split_by_people,
)
from opencloak.core.relight import local_gain

# progress key for single mode, where everyone vanishes together
EVERYONE = None


@dataclass
class StepResult:
    frame: np.ndarray
    coverage: float
    # anyone invisible (or fading)?
    invisible: bool
    # debug views
    alpha: np.ndarray | None
    seen: np.ndarray
    # per-person mode: ids currently invisible
    invisible_ids: set[int] = field(default_factory=set)
    # share of the frame segmented as people (after dropping specks)
    person_frac: float = 0.0


class Engine:
    """Frames and person masks in, the invisibility effect out. No devices or UI here."""

    def __init__(self, shape: tuple[int, int], cfg: Config = DEFAULT):
        self.cfg = cfg
        self.background = BackgroundModel(shape, cfg)
        # union of everyone, for background learning
        self._history = MaskHistory(cfg.mask_history)
        # single mode
        self.invisible = False
        # per-person mode
        self.invisible_ids: set[int] = set()
        self._person_history: dict[int, MaskHistory] = {}
        self._last_seen: dict[int, float] = {}
        # each person's latest pose mask, to stand in while the pose model misses them
        self._last_mask: dict[int, np.ndarray] = {}
        # 0 = fully visible, 1 = fully gone, per key (EVERYONE or a person id);
        # eased so vanishing fades instead of popping
        self._progress: dict[int | None, float] = {}
        self._last_t: float | None = None
        # smoothed seconds per frame, so learning runs on time, not frame counts
        self._dt: float | None = None
        self.room_diff = cfg.room_diff
        self.shimmer = cfg.shimmer
        self.grain = cfg.grain_match
        self._grain = Grain(shape)
        self.shadows = cfg.shadows
        self._shadow_rule = ShadowRule(
            cfg.shadow_min_drop, cfg.shadow_max_drop, cfg.shadow_max_spread, cfg.shadow_min_level
        )

    def toggle(self, person_id: int | None = EVERYONE) -> None:
        if person_id is EVERYONE:
            self.invisible = not self.invisible
        else:
            self.invisible_ids ^= {person_id}

    def toggle_people(self, ids: list[int]) -> None:
        """Space in per-person mode: hide everyone present, or bring everyone back."""
        if set(ids) <= self.invisible_ids:
            self.invisible_ids -= set(ids)
        else:
            self.invisible_ids |= set(ids)

    def reset_background(self) -> None:
        self.background.reset()
        self._history.clear()
        self._person_history.clear()

    def step(
        self,
        frame: np.ndarray,
        person_prob: np.ndarray,
        now: float,
        people: dict[int, np.ndarray] | None = None,
        arms: np.ndarray | None = None,
        hands: list[Hand] | None = None,
        held: np.ndarray | None = None,
    ) -> StepResult:
        """frame: HxWx3 uint8. person_prob: HxW float in [0, 1] covering everyone.
        people: per-person mode only, person id -> that person's HxW mask probability.
        arms: HxW bool from pose (arm bands, and in everyone mode its body masks), added to
        the person mask. hands: palm speeds; without them the room diff reaches the full band
        all around the person. held: HxW float, where the segmenter sees an object rather than
        the person; near a still hand that stays visible."""
        cfg = self.cfg
        if self._last_t is not None and now > self._last_t:
            # capped: one long stall (a camera hiccup) shouldn't make the next frame the room
            d = min(now - self._last_t, 0.2)
            self._dt = d if self._dt is None else 0.8 * self._dt + 0.2 * d
        person = drop_small_blobs(person_prob > cfg.mask_threshold, cfg.min_blob_frac)
        if arms is not None:
            # also keeps arms out of the learned room while the segmenter drops them
            person = person | arms
        held_zone = self._held_zone(held, hands, person.shape)
        if held_zone is not None:
            person &= ~held_zone

        masks: dict[int, np.ndarray] = {}
        unassigned = person
        if people is not None:
            people = self._hold_missing(people, now)
            ids = list(people)
            split, unassigned = split_by_people(
                person, [people[i] for i in ids], cfg.mask_threshold, cfg.assign_px
            )
            masks = dict(zip(ids, split, strict=True))
            for m in split:
                person = person | m

        covered = self._history.push(person)
        dist = distance_to(covered)
        # learning follows the segmenter alone: if the room really changed next to you (a bag
        # moved), it gets learned instead of hidden forever
        learn_mask = grow(dist, cfg.mask_grow_px + cfg.learn_margin_px)
        keep_out = None
        if self.background.coverage >= cfg.low_coverage:
            # the room is known; right next to someone it's lit by them (their soft shadow,
            # light bouncing off them, the camera's local tone mapping), and learning that
            # shows later as silhouettes of where they stood
            keep_out = grow(dist, cfg.mask_grow_px + cfg.learn_margin_known_px)
        if hands:
            # whatever a hand holds is outside the person mask and often held still; it's not
            # the room, and learning it would leave a ghost of it once it's moved
            held = np.zeros(covered.shape, np.uint8)
            for h in hands:
                c = tuple(int(v) for v in np.round(h.centre))
                r = max(1, round(cfg.learn_hand_keep_out * h.shoulder_width))
                cv2.circle(held, c, r, 1, -1)
            keep_out = held.view(bool) if keep_out is None else keep_out | held.view(bool)
        if held_zone is not None:
            keep_out = held_zone if keep_out is None else keep_out | held_zone
        if self.shadows and covered.any():
            near = grow(dist, cfg.shadow_band_px)
            self.background.update(frame, learn_mask, near, self._shadow_rule, keep_out, self._dt)
        else:
            self.background.update(frame, learn_mask, keep_out=keep_out, dt=self._dt)
        self._advance(now, people is not None, list(masks))

        plate = None
        if people is None:
            if (
                self.room_diff
                and self._progress.get(EVERYONE, 0.0) > 0
                and self.background.coverage > 0
            ):
                plate = self._plate(frame, dist)
                allow = block = None
                band = cfg.room_diff_band_px
                if hands is not None:
                    # reach far only where a hand is smearing; a slow hand is holding something
                    allow, block = self._hand_zones(hands, covered.shape)
                    band = cfg.room_diff_body_px
                extra = near_differences(
                    frame,
                    plate,
                    covered,
                    self.background.seen,
                    cfg.room_diff_level,
                    band,
                    cfg.room_diff_bridge_px,
                    cfg.room_diff_light_change,
                    shadow=self._shadow_rule if self.shadows else None,
                    allow=allow,
                    block=block,
                )
                if extra.any():
                    dist = distance_to(covered | extra)
            alpha = self._everyone_alpha(dist)
        else:
            alpha = self._people_alpha(masks, unassigned, now)
        if alpha is not None and held_zone is not None:
            # the grown, feathered edge (and arm bands, pose masks) would cover it again
            alpha[held_zone] = 0.0

        out = frame
        # nothing learned yet means nothing to show through; stay visible
        if alpha is not None and self.background.coverage > 0:
            if plate is None:
                plate = self._plate(frame, dist)
            if self.grain:
                sigma = min(self.background.noise, cfg.grain_max_sigma)
                plate = self._grain.apply(plate, sigma, alpha > 0)
            out = blend(frame, plate, alpha)
            out = self._shimmer(out, alpha, now)
        else:
            alpha = None

        present = self.invisible_ids & set(masks)
        return StepResult(
            out,
            self.background.coverage,
            self.invisible if people is None else bool(present),
            alpha,
            self.background.seen,
            present,
            cv2.countNonZero(person.view(np.uint8)) / person.size,
        )

    def _plate(self, frame: np.ndarray, dist: np.ndarray) -> np.ndarray:
        """The room to show, matched to the live wall around the people."""
        plate = self.background.plate()
        cfg = self.cfg
        if not cfg.relight:
            return plate
        # the room right next to people isn't learned once it's known, so it drifts from the
        # live picture as the camera re-tones (seen live: 13% darker, a grey silhouette); match
        # it to the room the camera sees there, past where their shadow is hidden; only there:
        # further out the room is up to date, and mixing that in only got halfway
        g0 = cfg.mask_grow_px
        around = ~grow(dist, g0 + cfg.relight_from_px) & grow(dist, g0 + cfg.relight_to_px)
        around &= self.background.seen
        gain = local_gain(
            frame,
            plate,
            around,
            cfg.relight_scale,
            cfg.exposure_max_change,
            cfg.relight_channel_spread,
        )
        if gain is None:
            return plate
        return cv2.convertScaleAbs(cv2.multiply(plate.astype(np.float32), gain))

    def _held_zone(
        self, held: np.ndarray | None, hands: list[Hand] | None, shape: tuple[int, int]
    ) -> np.ndarray | None:
        """What a still hand holds: the segmenter's objects that a slow palm touches."""
        # only still hands: a waving hand's object is a smear anyway
        if held is None or not hands:
            return None
        grip = np.zeros(shape, np.uint8)
        reach = np.zeros(shape, np.uint8)
        for h in hands:
            if not h.fast:
                c = tuple(int(v) for v in np.round(h.centre))
                cv2.circle(grip, c, max(1, round(self.cfg.held_grip * h.shoulder_width)), 1, -1)
                cv2.circle(reach, c, max(1, round(self.cfg.held_reach * h.shoulder_width)), 1, -1)
        objects = ((held > self.cfg.mask_threshold) & reach.view(bool)).astype(np.uint8)
        # only blobs the hand touches: the "object" class also covers headphones and glasses,
        # which should vanish with you even when a hand is near the head
        n, labels = cv2.connectedComponents(objects)
        touched = np.unique(labels[grip.view(bool) & objects.view(bool)])
        touched = touched[touched > 0]
        if n <= 1 or touched.size == 0:
            return None
        return np.isin(labels, touched)

    def _hand_zones(
        self, hands: list[Hand], shape: tuple[int, int]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Where the room diff may reach far (fast hands) and where it mustn't (slow hands)."""
        allow = np.zeros(shape, np.uint8)
        block = np.zeros(shape, np.uint8)
        for h in hands:
            c = tuple(int(v) for v in np.round(h.centre))
            if h.fast:
                cv2.circle(allow, c, round(self.cfg.room_diff_band_px), 1, -1)
            else:
                r = max(1, round(self.cfg.room_diff_slow_hand * h.shoulder_width))
                cv2.circle(block, c, r, 1, -1)
        return allow.view(bool), block.view(bool)

    def _shimmer(self, img: np.ndarray, alpha: np.ndarray, now: float) -> np.ndarray:
        if not self.shimmer:
            return img
        # 0 at either end of the fade, 1 halfway
        strength = max((4 * p * (1 - p) for p in self._progress.values()), default=0.0)
        if strength <= 0:
            return img
        # alpha already carries the fade; boost it so the whole body ripples, not just a ghost
        weight = cv2.min(alpha * 2.5, 1.0)
        amp = self.cfg.shimmer_px * img.shape[0] / 720
        return shimmer(img, weight, strength, now, amp)

    def _everyone_alpha(self, dist: np.ndarray) -> np.ndarray | None:
        p = self._progress.get(EVERYONE, 0.0)
        if p <= 0:
            return None
        return soft_alpha(dist, self.cfg.mask_grow_px, self.cfg.mask_feather_px) * p

    def _people_alpha(
        self, masks: dict[int, np.ndarray], unassigned: np.ndarray, now: float
    ) -> np.ndarray | None:
        cfg = self.cfg
        alpha = None
        visible = unassigned.copy()
        for pid, mask in masks.items():
            hist = self._person_history.setdefault(pid, MaskHistory(cfg.mask_history))
            covered = hist.push(mask)
            p = self._progress.get(pid, 0.0)
            if p <= 0:
                visible |= mask
                continue
            a = soft_alpha(distance_to(covered), cfg.mask_grow_px, cfg.mask_feather_px) * p
            alpha = a if alpha is None else np.maximum(alpha, a)
        self._forget_gone(now)
        if alpha is not None:
            # someone visible standing in front of an invisible person stays visible
            alpha[visible] = 0.0
        return alpha

    def _hold_missing(self, people: dict[int, np.ndarray], now: float) -> dict[int, np.ndarray]:
        """Adds invisible people the pose model just missed, at their last mask."""
        # the pose model drops a person for a frame now and then; without this their body
        # would flash back into view. The selfie pixels near the old mask still go to them.
        for pid, mask in people.items():
            self._last_seen[pid] = now
            self._last_mask[pid] = mask
        held = {
            pid: self._last_mask[pid]
            for pid in self.invisible_ids - set(people)
            if pid in self._last_mask
            # past this the tracker gives them a new id anyway
            and now - self._last_seen[pid] <= self.cfg.track_timeout_s
        }
        return {**people, **held}

    def _forget_gone(self, now: float) -> None:
        for pid, t in list(self._last_seen.items()):
            if now - t > self.cfg.forget_person_s:
                del self._last_seen[pid]
                self._last_mask.pop(pid, None)
                self._person_history.pop(pid, None)
                self._progress.pop(pid, None)
                self.invisible_ids.discard(pid)

    def _advance(self, now: float, per_person: bool, ids: list[int]) -> None:
        dt = 0.0 if self._last_t is None else now - self._last_t
        self._last_t = now
        rate = dt / self.cfg.transition_s if self.cfg.transition_s > 0 else 1.0
        if per_person:
            targets = {pid: float(pid in self.invisible_ids) for pid in ids}
        else:
            targets = {EVERYONE: float(self.invisible)}
        for key, target in targets.items():
            p = self._progress.get(key, 0.0)
            self._progress[key] = min(target, p + rate) if p < target else max(target, p - rate)
