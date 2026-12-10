from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # segmentation confidence above this counts as "person"
    mask_threshold: float = 0.5
    # blobs smaller than this share of the frame are false positives (a detached hand is ~1%)
    min_blob_frac: float = 0.004
    # with the multiclass segmenter, a blob is someone only if this share of it is hair or skin
    # (a chair is "clothes" to it; the back of a head is still hair)
    person_min_bare_frac: float = 0.02
    # union this many recent masks so fast moves don't leave a trail
    mask_history: int = 3
    # per-person mode: selfie-mask pixels within this distance of a pose mask belong to that person
    assign_px: float = 40.0
    # keep a person's id through brief dropouts (turning sideways, an arm across the face)
    track_timeout_s: float = 1.0
    # per-person mode: drop an id's invisibility after they've been gone this long
    forget_person_s: float = 5.0
    # grow the mask; segmentation misses the outline (hair, fingers) and leaves a halo
    mask_grow_px: int = 10
    # soft edge width so the cut-out doesn't look like a sticker
    mask_feather_px: int = 15
    # extra margin when learning, so blurry body edges never leak into the background
    learn_margin_px: int = 20
    # ...and this much once the room is mostly known (coverage at low_coverage): right next to
    # someone the room is lit by them, and learning it leaves silhouettes of where they stood
    learn_margin_known_px: int = 150
    # so the frozen room there drifts as the camera re-tones; match the fill to the live room
    # measured in a ring this far beyond the grown person (past where their shadow is hidden)...
    relight: bool = True
    relight_from_px: float = 60
    # ...to this far: the frozen room reaches ~150 px, but people move, so its outer part is
    # half re-learned (live, a ring out to 160 px matched only halfway, out to 100 px nearly all)
    relight_to_px: float = 100
    # ...in cells this scale, at most exposure_max_change off, every channel within this
    relight_scale: float = 0.125
    relight_channel_spread: float = 0.1
    # never learn within this radius of a palm (shoulder widths): that's whatever they hold
    learn_hand_keep_out: float = 1.0
    # frames a pixel must stay clear before we trust it (~0.3s); too low and motion leaves ghosts
    # (this and bg_alpha are per frame at 30 fps; the engine scales them to the real frame rate)
    learn_after_frames: int = 10
    # EMA rate: follows slow lighting changes without smearing in noise
    bg_alpha: float = 0.05
    # fill holes at reduced scale; the fill is a soft blur anyway
    fill_scale: float = 0.25
    # refresh the fill every N frames while it's in use
    fill_every_frames: int = 15
    # follow the camera's auto exposure, so the area behind you matches the live room
    exposure_match: bool = True
    # exposure is tracked on a small frame; it's a smooth, whole-scene effect
    exposure_scale: float = 0.125
    # need this share of person-free, unclipped pixels to trust a frame's exposure change
    exposure_min_static: float = 0.1
    # compare against a reference frame this many frames old (then take a new one)
    exposure_rekey_frames: int = 30
    # never correct the background by more than this (a bad estimate stays a small error)
    exposure_max_change: float = 0.25
    # add sensor noise to the room behind someone: it's an average of many frames, so it's
    # smoother than the live picture and the cut-out shows as a clean patch
    grain_match: bool = True
    # measure the live noise every this many frames (it changes with light, not per frame)
    grain_every_frames: int = 10
    # never add more than this (0-255 std dev); a busy scene can inflate the estimate
    grain_max_sigma: float = 8.0
    # also hide what clearly differs from the captured room right next to someone: blurred
    # fast hands, hair the segmenter misses, their shadow
    room_diff: bool = True
    # a pixel differing from the room by more than this (0-255, strongest channel) is "them";
    # sensor noise and leftover exposure mismatch stay well under it
    room_diff_level: int = 30
    # ...within this many pixels of a fast-moving hand (a fast raised arm smears ~200 px at 720p)
    room_diff_band_px: float = 250
    # ...or this close to the rest of them (stray hair, the mask lagging); tight, so whatever
    # they hold stays visible
    room_diff_body_px: float = 60
    # ...and never within this radius of a slow hand (shoulder widths): that's something held
    room_diff_slow_hand: float = 0.6
    # ...and connected to it, bridging gaps up to this wide (a blurred edge can fade out)
    room_diff_bridge_px: float = 24
    # ...but not a lighting change: every channel scaled alike, by at most this much
    room_diff_light_change: float = 0.25
    # find held objects with MediaPipe's multiclass segmenter (needs a GPU; else the plain one)
    multiclass: bool = True
    # what it calls an object (not hair, skin or clothes) and that touches a still palm, within
    # this many shoulder widths of it, is something held and stays visible...
    held_grip: float = 0.3
    # ...up to this far from the palm (a long bottle, not the headphones it's next to)
    held_reach: float = 1.5
    # a shadow darkens the room next to someone, every channel by about the same ratio; don't
    # learn it into the room, and hide it along with an invisible person
    shadows: bool = True
    # ...within this many pixels of a person
    shadow_band_px: float = 250
    # ...darker than the room by at least this share (less is noise or exposure jitter)...
    shadow_min_drop: float = 0.08
    # ...but not by more than this (that's a dark object, not a shadow)
    shadow_max_drop: float = 0.7
    # ...with the channels' ratios this close together (a sleeve changes colour, a shadow doesn't)
    shadow_max_spread: float = 0.15
    # ...and by at least this many levels (in dark corners the ratio is just noise)
    shadow_min_level: int = 10
    # add arm bands from the pose model to the person mask
    arms: bool = True
    # band thickness along each arm, in shoulder widths (a forearm is ~0.2; extra covers the
    # one-frame-old pose used in everyone mode)
    arm_width: float = 0.35
    # radius of the hand disc around each palm, in shoulder widths
    arm_hand: float = 0.3
    # skip arm segments the pose model is guessing (out of frame, hidden)
    arm_min_visibility: float = 0.5
    # hand disc radius for a slow hand, no finger bands: the segmenter sees a still hand, and
    # more would hide what it holds
    arm_hand_slow: float = 0.12
    # a palm faster than this (shoulder widths / s) smears; holding something up is slower
    hand_fast_speed: float = 2.0
    # ...and stays "fast" this long after slowing down, since the smear trails it
    hand_fast_hold_s: float = 0.3
    # fade in/out duration for vanish/reappear
    transition_s: float = 0.3
    # heat-haze ripple during the fade, strongest halfway through
    shimmer: bool = True
    # how far the ripple shifts pixels sideways at its peak, at 720p (scales with height)
    shimmer_px: float = 6.0
    # below this coverage, hint the user to move around
    low_coverage: float = 0.85
    # start-up capture: the room must stay empty and still this long; restarts if not
    capture_countdown_s: float = 3.0
    # a pixel changed by more than this (0-255, after a slight blur) between frames is moving
    motion_level: int = 25
    # more than this share of moving pixels means something is moving (a pet, a door)
    motion_frac: float = 0.003
    # how long "got it" stays up
    capture_done_s: float = 2.0
    # keep retrying a camera that stopped sending frames (sleep/wake, a USB blip) this long
    camera_lost_s: float = 10.0
    # recordings play at this fixed rate; frames are repeated or skipped to keep real time
    record_fps: float = 30
    # the GIF beside each recording: small, so it's shareable
    gif_width: int = 480
    gif_fps: float = 15
    # GIFs balloon fast (~1 MB/s); only the start of a long recording goes in
    gif_max_s: float = 15


DEFAULT = Config()


@dataclass(frozen=True)
class ClapConfig:
    # distances are in shoulder widths, so how far you sit from the camera doesn't matter
    # the palm gap must shrink by at least this much (natural claps start ~0.5-0.8 apart)...
    min_drop: float = 0.5
    # ...ending with the closest hand points this close: touching, give or take landmark jitter
    # (the pose model's hand points sit inside the hand, so it never reads exactly 0)...
    meet_max: float = 0.15
    # ...closing at least this fast (shoulder widths / s); rubbing or slowly joining hands is slower
    min_speed: float = 3.0
    # how far back to look for the widest point before the hands met
    lookback_s: float = 0.4
    # palms meeting at very different heights are stacked forearms, not a clap
    max_height_diff: float = 0.4
    # after the palms meet, watch this long for them passing each other (crossing arms)
    confirm_s: float = 0.15
    # how far past each other the palms must get to count as crossed (absorbs landmark jitter)
    cross_margin: float = 0.15
    # hands must separate past this before the same person can clap again
    rearm: float = 0.6
    # double-clap mode: second clap within this window
    double_window_s: float = 0.7
    # one toggle per clap, even if detection jitters
    cooldown_s: float = 1.0
    # forget a person's clap state when they're gone this long (matches the tracker)
    person_timeout_s: float = 1.0
    # ignore bodies whose shoulders the model isn't sure about
    min_visibility: float = 0.5
    # ...or whose wrists it isn't (hands off-screen or hidden)
    min_hand_visibility: float = 0.5


DEFAULT_CLAP = ClapConfig()
