"""Differential ANSI renderer: only changed cells are written, one buffered write per frame."""
from __future__ import annotations

import numpy as np


class Renderer:
    def __init__(self, out_write, width: int, height: int):
        """`out_write(bytes)` receives each frame's output."""
        self._write = out_write
        self.resize(width, height)
        self.bytes_last = 0

    def resize(self, width: int, height: int) -> None:
        self.width, self.height = width, height
        self.prev_chars = np.full((height, width), 0, dtype=np.uint32)   # 0 = unknown -> repaint
        self.prev_colors = np.zeros((height, width), dtype=np.uint8)
        self._clear_pending = True

    def new_buffers(self):
        return (np.full((self.height, self.width), 32, dtype=np.uint32),
                np.zeros((self.height, self.width), dtype=np.uint8))

    def invalidate(self) -> None:
        self.prev_chars[:] = 0
        self._clear_pending = True

    def put_text(self, chars, colors, x: int, y: int, text: str, color: int) -> None:
        """Write `text` into the buffers (clipped to the screen)."""
        if not (0 <= y < self.height):
            return
        for k, ch in enumerate(text):
            xx = x + k
            if 0 <= xx < self.width:
                chars[y, xx] = ord(ch)
                colors[y, xx] = color

    def present(self, chars: np.ndarray, colors: np.ndarray) -> int:
        colors = np.where(chars == 32, 0, colors)
        changed = (chars != self.prev_chars) | (colors != self.prev_colors)
        parts: list[str] = []
        if self._clear_pending:
            parts.append("\x1b[48;5;16m\x1b[2J")
            self._clear_pending = False
        ys, xs = np.nonzero(changed)
        if len(ys):
            cs = chars[ys, xs].tolist()
            cl = colors[ys, xs].tolist()
            ys_l, xs_l = ys.tolist(), xs.tolist()
            last_y, last_x, last_c = -1, -2, -1
            for y, x, ch, c in zip(ys_l, xs_l, cs, cl):
                if y != last_y or x != last_x + 1:
                    parts.append(f"\x1b[{y + 1};{x + 1}H")
                if ch != 32 and c != last_c:
                    parts.append(f"\x1b[38;5;{c}m")
                    last_c = c
                parts.append(chr(ch))
                last_y, last_x = y, x
        self.prev_chars = chars
        self.prev_colors = colors
        if not parts:
            self.bytes_last = 0
            return 0
        data = "".join(parts).encode("utf-8")
        self._write(data)
        self.bytes_last = len(data)
        return len(data)
