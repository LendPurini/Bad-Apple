"""Central configuration for the Bad Apple self-rewriting terminal.

Everything tunable lives here.  By default the ENTIRE video plays; the end comes from ffprobe,
never from a constant in this file.
"""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------- source media
SOURCE_VIDEO = Path.home() / "Desktop" / "Bad Apple" / "assets" / "bad_apple.mp4"
if not SOURCE_VIDEO.exists() and (PROJECT_ROOT / "assets" / "bad_apple.mp4").exists():
    SOURCE_VIDEO = PROJECT_ROOT / "assets" / "bad_apple.mp4"

# Optional separate audio file (used only if the MP4 has no audio stream).
# The same playback range is cut from it.
AUDIO_FILE: Path | None = None

# This MP4 is a 1280x640 composite: the clean silhouette is the top-right
# 640x320 quadrant (the rest is a glitched copy and a photo montage).
# (x, y, width, height) in source pixels; None = use the whole frame.
SOURCE_CROP: tuple[int, int, int, int] | None = (640, 0, 640, 320)

# ------------------------------------------------------------------ playback range
# The whole video plays by default: [0, duration-from-ffprobe].  Nothing here is a timestamp of the
# file; the optional trim is only used when set (or via `--start/--end` on the command line).
TRIM_START = 0.0
TRIM_END: float | None = None   # None = the actual end of the video
SEGMENT_LOOP = False            # True: replay automatically instead of showing the end screen

# ------------------------------------------------------------------- rendering
# The picture is fitted to the *live* terminal size (see video_processor.fit_grid); these only bound it.
MAX_COLS = 480           # safety cap on the raster width, in character cells
MIN_COLS = 40            # below this (or MIN_ROWS) the "enlarge the terminal" message is shown
MIN_ROWS = 10
CHAR_ASPECT = 0.5        # cell width / cell height; used when the terminal does not report pixel sizes
FPS = 30                 # target render rate
THRESHOLD = 128          # 0-255 grayscale cut-off; brighter => "white"
# Which pixels become characters.  "bright": white pixels; "dark": black pixels; "auto": whichever
# colour is the minority in the scene (with hysteresis), so the figure is always the thing built from
# code (Bad Apple alternates white-on-black and black-on-white scenes).
POLARITY = "auto"
POLARITY_HYSTERESIS = (0.38, 0.62)   # bright-coverage below/above which "auto" switches polarity
CACHE_WIDTH = 512        # width of the resolution-independent frame cache (height follows the crop)
CHAR_PALETTE = " .,:;!|/\\()[]{}<>+-=*#%@ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

# ----------------------------------------------------------------- transformation
TRANSFORM_DURATION = 2.0     # seconds from ENTER until playback starts
SCATTER_FRACTION = 0.35      # share of TRANSFORM_DURATION spent disintegrating
SCATTER_RADIUS = (6.0, 14.0)  # how far (cells) letters fly when breaking apart
PARTICLE_DENSITY = 1.0       # 1.0 = a code character in every cell; <1 thins the code
PARTICLE_LEAD = 0.12         # seconds: retarget to the frame this far ahead so motion lands on time
MOVE_MIN, MOVE_MAX = 0.08, 0.22   # per-frame particle travel time bounds (seconds)
MOVE_PER_CELL = 0.010
END_HOLD = 0.6               # seconds to hold the last frame before dissolving back to code
END_DURATION = 1.6           # seconds the letters take to flow back into source code
CODE_SEED = 7

# ---------------------------------------------------------------------- colours
CYAN_RGB = (0, 235, 255)
WHITE_RGB = (255, 255, 255)
BACKGROUND = "black"
CODE_BRIGHTNESS = (0.45, 1.0)

# ------------------------------------------------------------------------ audio
AUDIO_ENABLED = True
AUDIO_VOLUME = 100           # ffplay -volume (0-100)
# Seconds between spawning ffplay and sound actually coming out.  Measured at runtime from ffplay's
# own audio clock (typically ~0.27 s); this value is only the fallback.
AUDIO_LATENCY_FALLBACK = 0.27
AUDIO_LATENCY_TRIM = 0.0     # manual fine-tune added on top (seconds)

# ------------------------------------------------------------------------ cache
CACHE_DIR = PROJECT_ROOT / "cache"
CONTACT_SHEET = CACHE_DIR / "contact_sheet.jpg"
CACHE_FORMAT_VERSION = 2
