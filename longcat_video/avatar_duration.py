"""Frame timing shared by the Avatar API and demo generators (no GPU imports)."""
import math
from decimal import Decimal, ROUND_CEILING


DEFAULT_NUM_FRAMES = 93
NUM_COND_FRAMES = 13
AVATAR_FPS = 25
MIN_SEGMENT_SECONDS = 4
MAX_SEGMENT_SECONDS = 15


def frames_for_seconds(seconds, fps=AVATAR_FPS):
    """Round a requested clip duration up to a supported 4n+1 frame count."""
    if seconds is None:
        return DEFAULT_NUM_FRAMES
    if not math.isfinite(seconds) or not MIN_SEGMENT_SECONDS <= seconds <= MAX_SEGMENT_SECONDS:
        raise ValueError(f'segment_seconds must be finite and between '
                         f'{MIN_SEGMENT_SECONDS} and {MAX_SEGMENT_SECONDS} (inclusive)')
    blocks = ((Decimal(str(seconds)) * fps - 1) / 4).to_integral_value(rounding=ROUND_CEILING)
    return 4 * int(blocks) + 1


def total_frames(num_segments, num_frames=DEFAULT_NUM_FRAMES):
    return num_frames + (num_segments - 1) * (num_frames - NUM_COND_FRAMES)


def segments_for_seconds(seconds, num_frames=DEFAULT_NUM_FRAMES):
    extra = (Decimal(str(seconds)) * AVATAR_FPS - num_frames) / (num_frames - NUM_COND_FRAMES)
    return max(1, 1 + int(extra.to_integral_value(rounding=ROUND_CEILING)))
