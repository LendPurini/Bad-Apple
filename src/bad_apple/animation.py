"""Playback timeline and the top-level animation state machine."""
from __future__ import annotations

import logging
import time
from enum import Enum, auto

import numpy as np

from bad_apple import codegen, config
from bad_apple.input_handler import Key
from bad_apple.particle_system import ParticleSystem
from bad_apple.renderer import Renderer
from bad_apple.utils import build_color_lut
from bad_apple.video_processor import fit_grid

log = logging.getLogger("badapple")


class Timeline:
    """Master playback clock for the video.

    elapsed() is seconds of *playback* (pauses excluded).  It is negative before the start
    instant, which lets the caller schedule the start to coincide with the audio actually
    becoming audible.  source_time() maps it back onto the original MP4's timeline.
    """

    def __init__(self, segment_start: float, duration: float, clock=time.monotonic):
        self.segment_start = float(segment_start)
        self.duration = float(duration)
        self._clock = clock
        self._origin: float | None = None
        self._paused_at: float | None = None

    @property
    def running(self) -> bool:
        return self._origin is not None and self._paused_at is None

    @property
    def paused(self) -> bool:
        return self._paused_at is not None

    @property
    def started(self) -> bool:
        return self._origin is not None

    def start(self, at: float | None = None) -> None:
        self._origin = self._clock() if at is None else at
        self._paused_at = None

    def restart(self, at: float | None = None) -> None:
        self.start(at)

    def stop(self) -> None:
        self._origin = None
        self._paused_at = None

    def pause(self) -> None:
        if self.running:
            self._paused_at = self._clock()

    def resume(self, at: float | None = None) -> None:
        """Continue from the paused position, as if the pause ended at time `at` (default: now)."""
        if self.paused:
            at = self._clock() if at is None else at
            self._origin += at - self._paused_at
            self._paused_at = None

    def elapsed(self, now: float | None = None) -> float:
        if self._origin is None:
            return 0.0
        now = self._clock() if now is None else now
        if self._paused_at is not None:
            now = self._paused_at
        return now - self._origin

    def source_time(self, now: float | None = None) -> float:
        return self.segment_start + min(max(self.elapsed(now), 0.0), self.duration)

    @property
    def finished(self) -> bool:
        return self.started and self.elapsed() >= self.duration

    def frame_index(self, times: np.ndarray, lookahead: float = 0.0, now: float | None = None) -> int:
        """Index of the frame whose presentation time is the latest one <= elapsed + lookahead."""
        t = self.elapsed(now) + lookahead
        i = int(np.searchsorted(times, t, side="right")) - 1
        return min(max(i, 0), len(times) - 1)


# =============================================================================== App
C_WHITE, C_CYAN, C_DIM, C_WARN = 231, 51, 244, 214


class Phase(Enum):
    IDLE = auto()
    TRANSFORM = auto()
    PREROLL = auto()    # letters are in place; waiting for the audio to actually start
    PLAYING = auto()
    ENDING = auto()
    DONE = auto()


class App:
    """The whole experience as a state machine driven by step(); run() is just a paced loop."""

    def __init__(self, segment, size_fn, write_fn, poll_fn, audio=None, audio_note: str = "",
                 clock=time.monotonic, fps: float = config.FPS, loop: bool = config.SEGMENT_LOOP,
                 cell_aspect_fn=None):
        self.seg = segment
        self.size_fn, self.poll_fn, self.audio, self.audio_note = size_fn, poll_fn, audio, audio_note
        self.clock, self.fps, self.loop = clock, fps, loop
        self.cell_aspect_fn = cell_aspect_fn or (lambda: config.CHAR_ASPECT)
        self.cols = self.rows = 1                  # live raster size, recomputed from the terminal size
        self._mask_memo: tuple | None = None
        self.timeline = Timeline(segment.spec.start, segment.duration, clock)
        self.lut = build_color_lut(config.CYAN_RGB, config.WHITE_RGB)
        self.phase = Phase.IDLE
        self.paused = False
        self.quit = False
        self.sim_t = 0.0
        self._last_clock = clock()
        self.frame_idx = -1
        self._stage = 0
        self._phase_t0 = 0.0
        self._ready_deadline = 0.0
        self.too_small = False
        self._pause_pos = 0.0
        self._resuming = False
        self.audio_failed_note = ""
        self.stats = {"frames": 0, "late": 0, "max_ms": 0.0, "bytes": 0, "audio_latency": None, "resizes": 0,
                      "max_frame_bytes": 0}
        w, h = size_fn()
        self.renderer = Renderer(write_fn, w, h)
        self.too_small = not self.fits()
        self._build(w, h)

    # ------------------------------------------------------------------- layout
    @property
    def canvas_h(self) -> int:
        return self.renderer.height - 1          # last row = status line

    def fits(self) -> bool:
        return self.renderer.width >= config.MIN_COLS and self.canvas_h >= config.MIN_ROWS

    def _layout(self, w: int, h: int) -> None:
        """Fit the picture to the live terminal: biggest raster with the source's true shape."""
        aw, ah = self.seg.spec.aspect
        self.cols, self.rows = fit_grid(w, h - 1, aw, ah, self.cell_aspect_fn(), config.MAX_COLS)
        self._mask_memo = None

    def _offsets(self):
        return (self.renderer.width - self.cols) // 2, (self.canvas_h - self.rows) // 2

    def _mask(self, idx: int):
        """Target cells of frame `idx` at the CURRENT grid size (read from the disk cache, polarity applied)."""
        key = (idx, self.cols, self.rows)
        if self._mask_memo is None or self._mask_memo[0] != key:
            self._mask_memo = (key, self.seg.mask(idx, self.cols, self.rows))
        return self._mask_memo[1]

    def _build(self, w: int, h: int) -> None:
        self._layout(w, h)
        ch, mix, bright = codegen.generate(w, h - 1, config.CODE_SEED)
        if config.PARTICLE_DENSITY < 1.0:
            rng = np.random.default_rng(config.CODE_SEED)
            ch = np.where(rng.random(ch.shape) <= config.PARTICLE_DENSITY, ch, 32).astype(np.uint32)
        n_code = int((ch != 32).sum())
        reserve = max(0, self.rows * self.cols - n_code) + 64
        self.ps = ParticleSystem(w, h - 1, ch, mix, bright, reserve=reserve, seed=config.CODE_SEED)
        self.ps.update(self.sim_t)

    # ------------------------------------------------------------------ control
    def _begin_transform(self, full: bool) -> None:
        self.phase = Phase.TRANSFORM
        self._phase_t0 = self.sim_t
        self.frame_idx = 0
        self.timeline.stop()
        if self.audio:
            self.audio.stop()
        offx, offy = self._offsets()
        if full:
            self._scatter_dur = config.TRANSFORM_DURATION * config.SCATTER_FRACTION
            self._assemble_dur = config.TRANSFORM_DURATION - self._scatter_dur
            self.ps.scatter(self.sim_t, self._scatter_dur)
            self._stage = 0
        else:                                         # quick rewind during playback
            self._scatter_dur = 0.0
            self._assemble_dur = 0.6
            self.ps.assign_mask(self._mask(0), offx, offy, self.sim_t, "transform", self._assemble_dur)
            self._stage = 1

    def _handle_key(self, key: Key) -> None:
        if key in (Key.ESCAPE, Key.QUIT):
            self.quit = True
        elif key is Key.ENTER:
            if self.phase is Phase.IDLE:
                self._begin_transform(full=True)
            elif self.phase is Phase.DONE:
                self._replay()
        elif key is Key.SPACE and self.phase in (Phase.TRANSFORM, Phase.PREROLL, Phase.PLAYING):
            self._toggle_pause()
        elif key is Key.RESTART and self.phase is not Phase.IDLE:
            self._replay()

    def _replay(self) -> None:
        self.paused = False
        quick = self.phase in (Phase.TRANSFORM, Phase.PREROLL, Phase.PLAYING)
        if not quick:      # ENDING / DONE: letters must first be code again
            self._build(self.renderer.width, self.renderer.height)
        self._begin_transform(full=not quick)

    def _toggle_pause(self) -> None:
        self.paused = not self.paused
        if self.paused:
            self._pause_pos = max(self.timeline.elapsed(), 0.0) if self.timeline.started else 0.0
            self._resuming = False
            self.timeline.pause()
            if self.audio:
                self.audio.pause()            # kills ffplay: SIGSTOP would make it skip audio
        elif self.phase is Phase.PREROLL:
            self._start_audio()               # audio never became audible: begin it again
        elif self.phase is Phase.PLAYING and self.audio:
            try:
                self.audio.resume(self._pause_pos)
                self._resuming, self._ready_deadline = True, self.clock() + 0.7
            except Exception as e:
                self._audio_lost(f"audio error: {e}")
                self.timeline.resume()
        else:
            self.timeline.resume()

    def _audio_lost(self, note: str) -> None:
        log.warning(note)
        self.audio_failed_note = note
        if self.audio:
            self.audio.stop()
        self.audio = None
        self._resuming = False

    # -------------------------------------------------------------------- update
    def _start_audio(self) -> None:
        self.phase = Phase.PREROLL
        self._ready_deadline = self.clock() + 0.7
        if self.audio:
            try:
                self.audio.start()
            except Exception as e:  # AudioError or OS error: keep going silently, say so
                log.warning("audio start failed: %s", e)
                self.audio_failed_note = f"audio unavailable: {e}"
                self.audio = None

    def _begin_playback(self) -> None:
        now = self.clock()
        trim = config.AUDIO_LATENCY_TRIM
        if self.audio and self.audio.started_at is not None:
            at = self.audio.started_at + trim
            self.stats["audio_latency"] = self.audio.startup_latency()
        elif self.audio:
            at = self.audio.spawned_at + config.AUDIO_LATENCY_FALLBACK + trim
        else:
            at = now
        self.timeline.start(at)
        self.phase = Phase.PLAYING

    def _advance(self, dt: float) -> None:
        offx, offy = self._offsets()
        if self.phase is Phase.TRANSFORM:
            te = self.sim_t - self._phase_t0
            if self._stage == 0 and te >= self._scatter_dur:
                self.ps.assign_mask(self._mask(0), offx, offy, self.sim_t, "transform", self._assemble_dur)
                self._stage = 1
            elif self._stage == 1 and te >= self._scatter_dur + self._assemble_dur and self.ps.settled():
                self._start_audio()
        if self.phase is Phase.PREROLL and not self.paused:
            if self.audio is not None and self.audio.failed:
                self._audio_lost(f"audio error: {self.audio.error_text()}")
            if self.audio is None or self.audio.started_at is not None or self.clock() >= self._ready_deadline:
                self._begin_playback()
        if self.phase is Phase.PLAYING and not self.paused:
            if self._resuming:               # re-anchor the video clock to the instant the audio restarts
                if self.audio is None or self.audio.failed:
                    if self.audio is not None:
                        self._audio_lost(f"audio error: {self.audio.error_text()}")
                    self._resuming = False
                    self.timeline.resume()
                elif self.audio.started_at is not None:
                    self.timeline.resume(at=self.audio.started_at + config.AUDIO_LATENCY_TRIM)
                    self._resuming = False
                elif self.clock() >= self._ready_deadline:
                    self.timeline.resume(at=self.audio.spawned_at + config.AUDIO_LATENCY_FALLBACK)
                    self._resuming = False
            elif self.audio is not None and self.audio.failed:
                self._audio_lost(f"audio error: {self.audio.error_text()}")
            idx = self.timeline.frame_index(self.seg.times, config.PARTICLE_LEAD)
            if idx != self.frame_idx:
                self.ps.assign_mask(self._mask(idx), offx, offy, self.sim_t, "frame")
                self.frame_idx = idx
            if self.timeline.finished:
                if self.audio:
                    self.audio.stop()
                if self.loop:
                    self._replay_loop()
                else:
                    self.phase, self._stage, self._phase_t0 = Phase.ENDING, 0, self.sim_t
        if self.phase is Phase.ENDING:
            te = self.sim_t - self._phase_t0
            if self._stage == 0 and te >= config.END_HOLD:
                self.ps.return_home(self.sim_t, config.END_DURATION)
                self._stage = 1
            elif self._stage == 1 and te >= config.END_HOLD + config.END_DURATION and self.ps.settled():
                self.phase = Phase.DONE

    def _replay_loop(self) -> None:
        self.timeline.start()
        self.frame_idx = -1

    def _handle_resize(self, w: int, h: int) -> None:
        """Terminal changed size: re-fit the raster and redraw the CURRENT frame at the new size.

        Playback state (timeline, audio, frame index) is deliberately untouched.  The code art and the
        particle field are rebuilt from their sources (seeded generator, cached frame), so repeated
        resizes cannot accumulate coordinate error.
        """
        self.stats["resizes"] += 1
        self.renderer.resize(w, h)
        self.too_small = not self.fits()
        if self.too_small:
            if self.phase is Phase.PLAYING and not self.paused:
                self._toggle_pause()          # nothing visible to watch: hold picture and sound
            return
        self._build(w, h)
        if self.phase is Phase.TRANSFORM:
            self._begin_transform(full=False)
        elif self.phase in (Phase.PREROLL, Phase.PLAYING):
            offx, offy = self._offsets()
            self.ps.assign_mask(self._mask(max(self.frame_idx, 0)), offx, offy, self.sim_t, "snap")
            self.ps.update(self.sim_t)
        elif self.phase is Phase.ENDING:
            self.phase = Phase.DONE

    # -------------------------------------------------------------------- drawing
    def _status(self) -> tuple[str, int]:
        if self.too_small:
            return "", C_WARN
        p = self.phase
        if p is Phase.IDLE:
            return "[ ENTER ] EXECUTE      [ ESC ] EXIT", C_WHITE
        if p is Phase.DONE:
            return "[ R ] REPLAY      [ ESC ] EXIT", C_WHITE
        if self.paused:
            return "PAUSED    [ SPACE ] RESUME   [ R ] RESTART   [ ESC ] EXIT", C_WARN
        note = f"   ({self.audio_failed_note or self.audio_note})" if (self.audio_failed_note or self.audio_note) else ""
        if p is Phase.PLAYING:
            return (f"[ SPACE ] PAUSE   [ R ] RESTART   [ ESC ] EXIT    "
                    f"src {self.timeline.source_time():7.2f}s  frame {self.frame_idx + 1}/{self.seg.count}{note}"), C_DIM
        return (f"REWRITING...{note}" if p is not Phase.ENDING else "REASSEMBLING SOURCE..."), C_DIM

    def _compose(self):
        r = self.renderer
        chars, colors = r.new_buffers()
        if self.too_small:
            need = f"Terminal too small: need at least {config.MIN_COLS}x{config.MIN_ROWS + 1}, have {r.width}x{r.height}"
            for k, line in enumerate((need, "Enlarge the window to continue.")):
                r.put_text(chars, colors, max(0, (r.width - len(line)) // 2), r.height // 2 + k, line, C_WARN)
            return chars, colors
        ps = self.ps
        if self.phase is Phase.IDLE:           # a faint scan-line sweeps down the code
            band = (self.sim_t * 6.0) % (self.canvas_h + 6) - 3
            base = ps.alpha
            ps.alpha = np.clip(base + 0.35 * np.exp(-((ps.y - band) / 1.6) ** 2), 0, 1)
            ps.render(chars, colors, self.lut)
            ps.alpha = base
        else:
            ps.render(chars, colors, self.lut)
        text, col = self._status()
        r.put_text(chars, colors, max(0, (r.width - len(text)) // 2) if self.phase in (Phase.IDLE, Phase.DONE) else 1,
                   r.height - 1, text, col)
        if self.phase is Phase.DONE:
            msg = "S E Q U E N C E   C O M P L E T E"
            pad = " " * 6
            y = self.canvas_h // 2
            box = pad + msg + pad
            x = max(0, (r.width - len(box)) // 2)
            for dy in (-2, -1, 1, 2):
                r.put_text(chars, colors, x, y + dy, " " * len(box), C_WHITE)
            r.put_text(chars, colors, x, y, box, C_WHITE)
            r.put_text(chars, colors, x + len(pad), y, msg, C_CYAN)
        return chars, colors

    # ----------------------------------------------------------------------- loop
    def step(self, keys=()) -> None:
        t_start = self.clock()
        dt = min(t_start - self._last_clock, 0.1)
        self._last_clock = t_start
        w, h = self.size_fn()
        if (w, h) != (self.renderer.width, self.renderer.height):
            self._handle_resize(w, h)
        elif self.too_small and self.fits():
            self._handle_resize(w, h)
        for k in keys:
            self._handle_key(k)
        if self.too_small:
            chars, colors = self._compose()
            self.renderer.present(chars, colors)
            return
        if not self.paused:
            self.sim_t += dt
        self._advance(dt)
        self.ps.update(self.sim_t)
        chars, colors = self._compose()
        nbytes = self.renderer.present(chars, colors)
        self.stats["bytes"] += nbytes
        self.stats["max_frame_bytes"] = max(self.stats["max_frame_bytes"], nbytes)
        self.stats["frames"] += 1
        ms = (self.clock() - t_start) * 1000
        self.stats["max_ms"] = max(self.stats["max_ms"], ms)
        if ms > 40:
            log.warning("slow frame: %.1f ms phase=%s paused=%s bytes=%d", ms, self.phase.name, self.paused,
                        self.renderer.bytes_last)

    def run(self) -> None:
        period = 1.0 / self.fps
        next_t = self.clock()
        keys: list[Key] = []
        while not self.quit:
            self.step(keys)
            if self.quit:
                break
            next_t += period
            now = self.clock()
            if now > next_t + period:           # fell behind: drop the missed ticks, don't drift
                self.stats["late"] += 1
                next_t = now
            keys = self.poll_fn(max(0.0, next_t - self.clock()))
        if self.audio:
            self.audio.stop()
