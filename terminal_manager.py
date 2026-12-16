"""Owns the terminal: alternate screen, hidden cursor, cbreak input, guaranteed restoration."""
from __future__ import annotations

import atexit
import fcntl
import os
import shutil
import signal
import struct
import sys
import termios
import tty

ENTER_SEQ = "\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[48;5;16m\x1b[2J\x1b[H"   # alt screen, hide cursor, no autowrap
LEAVE_SEQ = "\x1b[0m\x1b[?7h\x1b[?25h\x1b[?1049l"


class TerminationRequested(Exception):
    """Raised from SIGTERM/SIGHUP handlers so that `finally` blocks run."""


class TerminalManager:
    def __init__(self, stdin_fd: int | None = None, out=None):
        self.fd = sys.stdin.fileno() if stdin_fd is None else stdin_fd
        self.out = out or sys.stdout
        self._saved_attrs = None
        self._saved_handlers: dict[int, object] = {}
        self.active = False

    def size(self) -> tuple[int, int]:
        s = shutil.get_terminal_size((80, 24))
        return s.columns, s.lines

    def cell_aspect(self, default: float = 0.5) -> float:
        """Character cell width/height from the terminal's reported pixel size (iTerm2 etc.).

        Terminal.app reports 0 pixels, in which case `default` is used.  Implausible values are ignored.
        """
        try:
            rows, cols, xpix, ypix = struct.unpack("HHHH", fcntl.ioctl(self.fd, termios.TIOCGWINSZ, b"\0" * 8))
            if rows and cols and xpix and ypix:
                a = (xpix / cols) / (ypix / rows)
                if 0.3 <= a <= 0.9:
                    return a
        except (OSError, ValueError, struct.error):
            pass
        return default

    def _raise_term(self, signum, frame):
        raise TerminationRequested(signal.Signals(signum).name)

    def enter(self) -> None:
        if self.active:
            return
        if not os.isatty(self.fd):
            raise RuntimeError("stdin is not a terminal; run this from Terminal.app / iTerm")
        self._saved_attrs = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)          # unbuffered keys, signals (Ctrl-C) still work
        for sig in (signal.SIGTERM, signal.SIGHUP):
            self._saved_handlers[sig] = signal.signal(sig, self._raise_term)
        self.active = True
        atexit.register(self.leave)
        self.out.write(ENTER_SEQ)
        self.out.flush()

    def leave(self) -> None:
        if not self.active:
            return
        self.active = False
        try:
            self.out.write(LEAVE_SEQ)
            self.out.flush()
        except (OSError, ValueError):
            pass
        if self._saved_attrs is not None:
            try:
                termios.tcsetattr(self.fd, termios.TCSADRAIN, self._saved_attrs)
                termios.tcflush(self.fd, termios.TCIFLUSH)
            except termios.error:
                pass
        for sig, h in self._saved_handlers.items():
            signal.signal(sig, h)
        self._saved_handlers.clear()

    def __enter__(self):
        self.enter()
        return self

    def __exit__(self, *exc):
        self.leave()
        return False
