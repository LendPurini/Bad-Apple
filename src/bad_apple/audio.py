"""Audio: extraction with ffmpeg, background playback with ffplay.

ffplay has no pause control, and SIGSTOP/SIGCONT does NOT work: the audio device clock keeps
running while the process is stopped, so ~the whole pause length of audio is skipped on resume
(measured).  Instead pause() kills the player and resume(offset) respawns it with `-ss offset`.

ffplay prints its audio clock ("M-A: <seconds>") every ~35 ms.  From it we derive the wall-clock
instant at which media time 0 became *audible* (the clock already accounts for the device buffer,
typically ~270 ms after spawn) and the app anchors the video timeline to that instant.  Measured
over 40 s the clock tracks the monotonic clock to ~1 ms/min, so no drift controller is needed.
"""
from __future__ import annotations

import atexit
import os
import re
import signal
import subprocess
import threading
import time
from pathlib import Path

from bad_apple import config


class AudioError(RuntimeError):
    pass


def extract_segment_audio(source: Path, start: float, end: float, out: Path) -> Path:
    """Cut [start, end] of `source`'s audio into a PCM WAV (cached by mtime)."""
    source, out = Path(source), Path(out)
    if end <= start:
        raise AudioError(f"invalid audio interval {start}-{end}")
    if out.exists() and out.stat().st_mtime >= source.stat().st_mtime and out.stat().st_size > 44:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.wav")
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.4f}", "-i", str(source), "-t", f"{end - start:.4f}",
           "-vn", "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(tmp)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError as e:
        raise AudioError("ffmpeg is not installed (brew install ffmpeg)") from e
    if r.returncode != 0 or not tmp.exists() or tmp.stat().st_size <= 44:
        tmp.unlink(missing_ok=True)
        raise AudioError(f"could not extract audio from {source}: {r.stderr.strip() or 'empty output'}")
    tmp.replace(out)
    return out


_LIVE: set["AudioPlayer"] = set()


@atexit.register
def _kill_all():
    for p in list(_LIVE):
        p.stop()


class AudioPlayer:
    _CLOCK = re.compile(rb"(\d+\.\d+) M-A")
    _SETTLE_SAMPLES = 3
    _INFO = re.compile(r"^(Input #|\s*Duration:|\s*Stream #|\s*Metadata|\s+\S+\s*:|\s*nan|\s*\d+\.\d+\s+M-A)")

    def __init__(self, wav: Path, volume: int = config.AUDIO_VOLUME, ffplay: str = "ffplay"):
        self.wav = Path(wav)
        self.volume = max(0, min(100, int(volume)))
        self.ffplay = ffplay
        self.proc: subprocess.Popen | None = None
        self.started_at: float | None = None   # time.monotonic() at which media time `offset` was audible
        self.spawned_at: float | None = None
        self.error: str | None = None
        self.clock_pos: float | None = None    # latest audio clock reading (seconds into the WAV)
        self.clock_wall: float | None = None   # time.monotonic() of that reading
        self._paused = False
        self._reader: threading.Thread | None = None
        self._tail = b""
        self._offset = 0.0
        self._origins: list[float] = []

    # --- state -----------------------------------------------------------------
    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    @property
    def failed(self) -> bool:
        """The player died without playing.  ffplay exits 0 even on errors (bad file, no audio
        device), so "never reported an audio clock" counts as failure as well as a non-zero exit."""
        if self.proc is None or self.proc.poll() is None:
            return False
        if self.proc.returncode != 0:
            return True
        reader_done = self._reader is None or not self._reader.is_alive()
        return reader_done and self.started_at is None

    def start(self, offset: float = 0.0) -> None:
        """(Re)start playback of the WAV at `offset` seconds into it."""
        self.stop()
        if not self.wav.exists():
            raise AudioError(f"audio file missing: {self.wav}")
        cmd = [self.ffplay, "-nodisp", "-autoexit", "-hide_banner", "-loglevel", "info",
               "-volume", str(self.volume)]
        if offset > 0:
            cmd += ["-ss", f"{offset:.3f}"]
        cmd.append(str(self.wav))
        self.started_at = None
        self.error = None
        self._paused = False
        self._tail = b""
        self._offset = max(0.0, float(offset))
        self._origins = []
        self.clock_pos = self.clock_wall = None
        try:
            self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                         stderr=subprocess.PIPE, start_new_session=True)
        except FileNotFoundError as e:
            self.proc = None
            raise AudioError("ffplay is not installed (brew install ffmpeg)") from e
        self.spawned_at = time.monotonic()
        _LIVE.add(self)
        self._reader = threading.Thread(target=self._drain, args=(self.proc,), daemon=True)
        self._reader.start()

    def _drain(self, proc) -> None:
        fd = proc.stderr.fileno()
        while True:
            try:
                data = os.read(fd, 4096)
            except OSError:
                break
            if not data:
                break
            now = time.monotonic()
            if proc is self.proc:
                for m in self._CLOCK.findall(data):
                    pos = float(m)
                    self.clock_pos, self.clock_wall = pos, now
                    if self.started_at is None:
                        self._origins.append(now - (pos - self._offset))
                        if len(self._origins) >= self._SETTLE_SAMPLES:
                            self.started_at = sorted(self._origins)[len(self._origins) // 2]
            self._tail = (self._tail + data)[-2000:]
        if proc is self.proc and self.started_at is None and self._origins:
            self.started_at = sorted(self._origins)[len(self._origins) // 2]    # very short audio
        try:
            proc.stderr.close()
        except OSError:
            pass

    def startup_latency(self) -> float | None:
        if self.started_at is None or self.spawned_at is None:
            return None
        return self.started_at - self.spawned_at

    def error_text(self) -> str:
        if self.error:
            return self.error
        text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", self._tail.decode(errors="replace"))
        lines = [ln.strip() for ln in re.split(r"[\r\n]+", text) if ln.strip()]
        lines = [ln for ln in lines if not self._INFO.match(ln) and "M-A" not in ln]
        return lines[-1] if lines else "ffplay exited unexpectedly"

    def pause(self) -> None:
        """Silence immediately.  The caller remembers the position and calls resume(offset)."""
        if not self._paused:
            self.stop()
            self._paused = True

    def resume(self, offset: float) -> None:
        """Continue from `offset` seconds into the audio."""
        self._paused = False
        self.start(offset)

    def stop(self) -> None:
        """Kill the player now.  SIGKILL, not SIGTERM: ffplay needs ~250 ms to shut down on SIGTERM,
        which would freeze the render loop and leave the sound playing after pause/exit."""
        proc, self.proc = self.proc, None
        _LIVE.discard(self)
        if proc is None:
            return
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        proc.wait(timeout=2.0)
