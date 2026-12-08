from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # segmentation confidence above this counts as "person"
    mask_threshold: float = 0.5
    # grow the mask; segmentation misses the outline (hair, fingers) and leaves a halo
    mask_grow_px: int = 10
    # soft edge width so the cut-out doesn't look like a sticker
    mask_feather_px: int = 15
    # extra margin when learning, so blurry body edges never leak into the background
    learn_margin_px: int = 20
    # frames a pixel must stay clear before we trust it; one missed mask frame = a ghost
    learn_after_frames: int = 3
    # EMA rate: follows slow lighting changes without smearing in noise
    bg_alpha: float = 0.05
    # inpaint at reduced scale; it's slow at full res and blurry either way
    fill_scale: float = 0.25
    fill_radius_px: int = 3
    # refresh the fill every N frames while it's in use
    fill_every_frames: int = 15
    # fade in/out duration for vanish/reappear
    transition_s: float = 0.3
    # below this coverage, hint the user to move around
    low_coverage: float = 0.85


DEFAULT = Config()
