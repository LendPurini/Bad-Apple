"""Runs the real `python main.py` in a pseudo-terminal on synthetic media."""
import fcntl
import os
import pty
import re
import select
import shutil
import signal
import struct
import subprocess
import sys
import termios
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARGS = ["--crop", "none", "--volume", "0"]          # whole synthetic clip (3 s), silent


class Session:
    def __init__(self, args, rows=30, cols=100):
        self.pid, self.fd = pty.fork()
        if self.pid == 0:
            os.chdir(ROOT)
            os.environ["TERM"] = "xterm-256color"
            os.execv(sys.executable, [sys.executable, "main.py"] + args)
        fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
        self.buf = b""
        self.status = None

    def pump(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            if select.select([self.fd], [], [], 0.02)[0]:
                try:
                    d = os.read(self.fd, 65536)
                except OSError:
                    return
                if not d:
                    return
                self.buf += d

    def wait_for(self, text: bytes, timeout=10):
        end = time.time() + timeout
        while time.time() < end:
            if text in self.buf:
                return True
            self.pump(0.05)
        return False

    def send(self, b):
        os.write(self.fd, b)

    def exit_status(self, timeout=5):
        end = time.time() + timeout
        while time.time() < end:
            p, st = os.waitpid(self.pid, os.WNOHANG)
            if p:
                self.status = st
                return os.WEXITSTATUS(st) if os.WIFEXITED(st) else -os.WTERMSIG(st)
            self.pump(0.05)
        os.kill(self.pid, signal.SIGKILL)
        raise AssertionError("process did not exit")

    @property
    def text(self):
        return re.sub(rb"\x1b\[[0-9;?]*[A-Za-z]", b"", self.buf).decode(errors="replace")


def ffplay_pids():
    r = subprocess.run(["pgrep", "-f", "ffplay -nodisp"], capture_output=True, text=True)
    return r.stdout.split()


@pytest.fixture
def video(synth_video):
    return str(synth_video)


def test_full_run_to_completion_and_exit(video):
    s = Session(["--video", video] + ARGS)
    assert s.wait_for(b"EXECUTE"), "start screen never appeared"
    assert b"\x1b[?1049h" in s.buf and b"\x1b[?25l" in s.buf          # alt screen, hidden cursor
    s.send(b"\r")
    assert s.wait_for(b"REPLAY", timeout=15), "never reached the completion screen"
    s.send(b"\x1b")
    assert s.exit_status() == 0
    assert b"\x1b[?1049l" in s.buf and b"\x1b[?25h" in s.buf          # terminal restored
    assert "frames," in s.text                                       # run summary printed on exit
    assert ffplay_pids() == []


@pytest.mark.skipif(not shutil.which("ffplay"), reason="needs ffplay")
def test_audio_runs_during_playback_and_dies_on_exit(video):
    s = Session(["--video", video] + ARGS)
    assert s.wait_for(b"EXECUTE")
    s.send(b"\r")
    deadline = time.time() + 6
    seen = False
    while time.time() < deadline and not seen:
        s.pump(0.1)
        seen = bool(ffplay_pids())
    assert seen, "ffplay was never started"
    s.send(b"q")
    assert s.exit_status() == 0
    time.sleep(0.2)
    assert ffplay_pids() == []


def test_sigterm_while_playing_cleans_up(video):
    s = Session(["--video", video] + ARGS)
    s.wait_for(b"EXECUTE")
    s.send(b"\r")
    s.pump(2.5)
    os.kill(s.pid, signal.SIGTERM)
    s.exit_status()
    assert b"\x1b[?1049l" in s.buf and b"\x1b[?25h" in s.buf
    time.sleep(0.3)
    assert ffplay_pids() == []


def test_video_without_audio_runs_silently_with_a_clear_message(synth_silent_video):
    s = Session(["--video", str(synth_silent_video)] + ARGS)
    assert s.wait_for(b"EXECUTE")
    assert "no audio stream" in s.text
    s.send(b"\r")
    s.pump(3.5)
    assert ffplay_pids() == []
    s.send(b"\x1b")
    assert s.exit_status() == 0


def test_missing_video_explains_the_expected_location(tmp_path):
    s = Session(["--video", str(tmp_path / "nope.mp4")])
    code = s.exit_status()
    s.pump(0.3)
    assert code != 0
    assert "Video not found" in s.text and "bad_apple.mp4" in s.text


def test_terminal_too_small_at_launch(video):
    s = Session(["--video", video] + ARGS, rows=10, cols=30)
    code = s.exit_status()
    s.pump(0.2)
    assert code != 0 and "too small" in s.text.lower()


def test_resize_during_playback(video):
    s = Session(["--video", video] + ARGS, rows=30, cols=100)
    s.wait_for(b"EXECUTE")
    s.send(b"\r")
    s.pump(2.8)
    fcntl.ioctl(s.fd, termios.TIOCSWINSZ, struct.pack("HHHH", 22, 70, 0, 0))
    os.kill(s.pid, signal.SIGWINCH)
    s.pump(0.6)
    fcntl.ioctl(s.fd, termios.TIOCSWINSZ, struct.pack("HHHH", 8, 20, 0, 0))   # far too small
    os.kill(s.pid, signal.SIGWINCH)
    assert s.wait_for(b"Terminal too small", 3)
    fcntl.ioctl(s.fd, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 100, 0, 0))
    os.kill(s.pid, signal.SIGWINCH)
    s.pump(0.5)
    s.send(b"\x1b")
    assert s.exit_status() == 0
    assert b"\x1b[?1049l" in s.buf


def test_info_flag_needs_no_terminal(video):
    r = subprocess.run([sys.executable, "main.py", "--video", video, "--info", "--crop", "none"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and "playback range: 0.000s -> 3.0" in r.stdout      # whole file, end from ffprobe
    r = subprocess.run([sys.executable, "main.py", "--video", video, "--info", "--crop", "none",
                        "--start", "0.5", "--end", "2.0"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and "playback range: 0.500s -> 2.000s" in r.stdout   # trimming is opt-in


def test_invalid_segment_is_rejected(video):
    r = subprocess.run([sys.executable, "main.py", "--video", video, "--info", "--start", "5", "--end", "4"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0 and "Invalid segment" in r.stdout + r.stderr
