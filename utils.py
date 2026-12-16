"""Small shared helpers: easing, spatial ordering, 256-colour palette lookup."""
from __future__ import annotations

import logging
import shutil

import numpy as np

log = logging.getLogger("badapple")


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _spread_bits(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.uint32) & 0x0000FFFF
    v = (v | (v << 8)) & 0x00FF00FF
    v = (v | (v << 4)) & 0x0F0F0F0F
    v = (v | (v << 2)) & 0x33333333
    v = (v | (v << 1)) & 0x55555555
    return v


def morton(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Z-order code of integer coordinates; nearby cells get nearby codes."""
    return _spread_bits(np.maximum(x, 0)) | (_spread_bits(np.maximum(y, 0)) << 1)


def require_binary(name: str) -> str | None:
    return shutil.which(name)


# ---------------------------------------------------------------- 256-colour LUT
def _xterm_palette() -> np.ndarray:
    levels = [0, 95, 135, 175, 215, 255]
    pal = np.zeros((256, 3), dtype=np.int32)
    for i in range(216):
        pal[16 + i] = (levels[i // 36], levels[(i // 6) % 6], levels[i % 6])
    for i in range(24):
        pal[232 + i] = (8 + 10 * i,) * 3
    return pal


ALPHA_LEVELS = 12
MIX_LEVELS = 6


def build_color_lut(cyan, white) -> np.ndarray:
    """LUT[alpha_level, mix_level] -> xterm-256 index.

    alpha 0..1 scales brightness; mix 0..1 blends cyan -> white.  Terminal.app has no
    truecolor, so everything is quantised to the 240 usable palette entries.
    """
    pal = _xterm_palette()[16:]
    lut = np.zeros((ALPHA_LEVELS, MIX_LEVELS), dtype=np.uint8)
    cyan = np.array(cyan, dtype=np.float32)
    white = np.array(white, dtype=np.float32)
    for a in range(ALPHA_LEVELS):
        for m in range(MIX_LEVELS):
            rgb = (cyan + (white - cyan) * (m / (MIX_LEVELS - 1))) * (a / (ALPHA_LEVELS - 1))
            d = ((pal - rgb) ** 2).sum(axis=1)
            lut[a, m] = 16 + int(np.argmin(d))
    return lut
