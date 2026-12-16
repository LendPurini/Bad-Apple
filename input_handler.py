"""Non-blocking keyboard input (macOS/Linux, termios cbreak mode)."""
from __future__ import annotations

import os
import select
import time
from enum import Enum, auto


class Key(Enum):
    ENTER = auto()
    SPACE = auto()
    RESTART = auto()
    ESCAPE = auto()
    QUIT = auto()
    OTHER = auto()


_ESC_WAIT = 0.04   # a lone ESC is told apart from an arrow-key sequence by this timeout


def parse_keys(data: bytes) -> list[Key]:
    """Turn raw bytes into keys.  ESC-prefixed escape sequences (arrows etc.) are swallowed."""
    keys: list[Key] = []
    i = 0
    while i < len(data):
        b = data[i]
        if b == 0x1B:
            if i + 1 < len(data) and data[i + 1] in (ord("["), ord("O")):
                j = i + 2
                while j < len(data) and not (0x40 <= data[j] <= 0x7E):
                    j += 1
                i = j + 1
                keys.append(Key.OTHER)
                continue
            keys.append(Key.ESCAPE)
        elif b in (0x0D, 0x0A):
            keys.append(Key.ENTER)
        elif b == 0x20:
            keys.append(Key.SPACE)
        elif b in (ord("r"), ord("R")):
            keys.append(Key.RESTART)
        elif b in (ord("q"), ord("Q"), 0x03):
            keys.append(Key.QUIT)
        else:
            keys.append(Key.OTHER)
        i += 1
    return keys


class InputHandler:
    def __init__(self, fd: int):
        self.fd = fd

    def poll(self, timeout: float = 0.0) -> list[Key]:
        """Wait up to `timeout` seconds for input; return the keys pressed (possibly none)."""
        r, _, _ = select.select([self.fd], [], [], max(0.0, timeout))
        if not r:
            return []
        data = os.read(self.fd, 1024)
        if data == b"\x1b":    # maybe the start of an escape sequence: give the rest a moment
            r, _, _ = select.select([self.fd], [], [], _ESC_WAIT)
            if r:
                data += os.read(self.fd, 1024)
        return [k for k in parse_keys(data) if k is not Key.OTHER]
