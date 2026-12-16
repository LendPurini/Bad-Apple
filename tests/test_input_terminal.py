import os
import pty
import select
import subprocess
import sys
import textwrap
import time

import pytest

from bad_apple.input_handler import InputHandler, Key, parse_keys
from bad_apple.terminal_manager import ENTER_SEQ, LEAVE_SEQ

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.parametrize("raw,keys", [
    (b"\r", [Key.ENTER]), (b"\n", [Key.ENTER]), (b" ", [Key.SPACE]), (b"r", [Key.RESTART]),
    (b"R", [Key.RESTART]), (b"q", [Key.QUIT]), (b"Q", [Key.QUIT]), (b"\x03", [Key.QUIT]),
    (b"\x1b", [Key.ESCAPE]), (b"\x1b[A", [Key.OTHER]), (b"\x1b[1;5C", [Key.OTHER]),
    (b" r\r", [Key.SPACE, Key.RESTART, Key.ENTER]), (b"x", [Key.OTHER]),
])
def test_parse_keys(raw, keys):
    assert parse_keys(raw) == keys


def test_poll_is_non_blocking_and_reads_keys():
    r, w = os.pipe()
    h = InputHandler(r)
    t = time.monotonic()
    assert h.poll(0) == []
    assert time.monotonic() - t < 0.05
    os.write(w, b" \r")
    assert h.poll(0.5) == [Key.SPACE, Key.ENTER]
    os.write(w, b"\x1b[B")
    assert h.poll(0.5) == []                  # arrow keys are ignored, not mistaken for ESC
    os.write(w, b"\x1b")
    assert h.poll(0.5) == [Key.ESCAPE]


def run_in_pty(code: str, timeout=10):
    """Run `code` in a child attached to a pty; return (raw output, exit status)."""
    pid, fd = pty.fork()
    if pid == 0:
        os.chdir(ROOT)
        os.environ["PYTHONPATH"] = os.path.join(ROOT, "src")
        os.execv(sys.executable, [sys.executable, "-c", textwrap.dedent(code)])
    out = b""
    end = time.time() + timeout
    while time.time() < end:
        if select.select([fd], [], [], 0.1)[0]:
            try:
                d = os.read(fd, 65536)
            except OSError:
                break
            if not d:
                break
            out += d
    _, status = os.waitpid(pid, 0)
    return out, status


def test_terminal_state_restored_after_exception():
    out, status = run_in_pty("""
        import termios, sys
        from bad_apple.terminal_manager import TerminalManager
        fd = sys.stdin.fileno()
        before = termios.tcgetattr(fd)
        try:
            with TerminalManager() as t:
                assert termios.tcgetattr(fd) != before          # cbreak is active
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        assert termios.tcgetattr(fd) == before, "termios not restored"
        print("RESTORED")
    """)
    assert ENTER_SEQ.encode() in out and LEAVE_SEQ.encode() in out
    assert out.index(LEAVE_SEQ.encode()) > out.index(ENTER_SEQ.encode())
    assert b"RESTORED" in out
    assert os.WEXITSTATUS(status) == 0


def test_sigterm_restores_the_terminal():
    out, status = run_in_pty("""
        import os, signal, sys
        from bad_apple.terminal_manager import TerminalManager, TerminationRequested
        try:
            with TerminalManager():
                os.kill(os.getpid(), signal.SIGTERM)
                import time; time.sleep(2)
        except TerminationRequested:
            print("CAUGHT")
    """)
    assert b"CAUGHT" in out and LEAVE_SEQ.encode() in out


def test_requires_a_tty():
    r = subprocess.run([sys.executable, "-c",
                        "from bad_apple.terminal_manager import TerminalManager; TerminalManager().enter()"],
                       cwd=ROOT, capture_output=True, text=True, stdin=subprocess.DEVNULL,
                       env={**os.environ, "PYTHONPATH": os.path.join(ROOT, "src")})
    assert r.returncode != 0 and "terminal" in r.stderr.lower()


def test_cell_aspect_from_reported_pixel_size_and_fallback():
    out, _ = run_in_pty("""
        import fcntl, struct, sys, termios
        from bad_apple.terminal_manager import TerminalManager
        t = TerminalManager()
        fd = sys.stdin.fileno()
        fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 100, 800, 1600))   # 8x40 px cells
        print("IMPLAUSIBLE", t.cell_aspect(0.5))
        fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 100, 700, 600))    # 7x15 px cells
        print("REPORTED", round(t.cell_aspect(0.5), 3))
        fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 100, 0, 0))        # Terminal.app: no pixels
        print("FALLBACK", t.cell_aspect(0.47))
    """)
    text = out.decode()
    assert "IMPLAUSIBLE 0.5" in text          # 8/40 = 0.2 is rejected
    assert "REPORTED 0.467" in text           # 7/15 px: a plausible reported size is honoured
    assert "FALLBACK 0.47" in text
