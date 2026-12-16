"""End-to-end tests of the App state machine on synthetic media, driven by a fake clock."""
import numpy as np
import pytest

from bad_apple import config
from bad_apple import video_processor as vp
from bad_apple.animation import App, Phase
from bad_apple.input_handler import Key

DT = 1 / 30


class FakeAudio:
    def __init__(self, clock, latency=0.1):
        self.clock, self.latency = clock, latency
        self.calls = []
        self.started_at = self.spawned_at = None
        self.failed = False
        self.paused = False

    def start(self):
        self.calls.append("start")
        self.spawned_at = self.clock()
        self.started_at = None
        self._ready = self.clock() + self.latency

    def tick(self):
        if self.spawned_at is not None and self.started_at is None and self.clock() >= self._ready:
            self.started_at = self._ready

    def startup_latency(self):
        return self.started_at - self.spawned_at

    def pause(self):
        self.calls.append("pause")
        self.started_at = None

    def resume(self, offset):
        self.calls.append(f"resume:{offset:.2f}")
        self.spawned_at = self.clock()
        self.started_at = None
        self._ready = self.clock() + self.latency
    def stop(self): self.calls.append("stop")
    def error_text(self): return "boom"


@pytest.fixture
def segment(store):
    return store


class Rig:
    def __init__(self, segment, clock, size=(80, 24), audio=None, loop=False):
        self.clock, self.size = clock, size
        self.out = []
        self.audio = audio
        self.app = App(segment, lambda: self.size, self.out.append, lambda t: [], audio, "", clock=clock, loop=loop)
        self.app.cell_aspect_fn = lambda: config.CHAR_ASPECT

    def step(self, *keys):
        self.clock.advance(DT)
        if self.audio:
            self.audio.tick()
        self.app.step(list(keys))

    def run_until(self, cond, limit=1200):
        for _ in range(limit):
            if cond():
                return
            self.step()
        raise AssertionError(f"condition not reached; phase={self.app.phase}")

    def screen(self):
        r = self.app.renderer
        return r.prev_chars, r.prev_colors


@pytest.fixture
def rig(segment, clock):
    return Rig(segment, clock)


def test_starts_idle_with_code_and_prompt(rig):
    rig.step()
    chars, _ = rig.screen()
    assert rig.app.phase is Phase.IDLE
    assert (chars[:-1] != 32).mean() > 0.5                       # dense code
    assert "[ ENTER ] EXECUTE" in "".join(map(chr, chars[-1]))
    assert "[ ESC ] EXIT" in "".join(map(chr, chars[-1]))


def test_idle_ignores_space_and_restart(rig):
    rig.step(Key.SPACE, Key.RESTART)
    assert rig.app.phase is Phase.IDLE and not rig.app.paused


def test_enter_transforms_then_plays_then_ends(rig):
    rig.step(Key.ENTER)
    assert rig.app.phase is Phase.TRANSFORM
    rig.run_until(lambda: rig.app.phase is Phase.PLAYING)
    assert rig.app.sim_t >= config.TRANSFORM_DURATION - 0.1
    rig.run_until(lambda: rig.app.phase is Phase.ENDING)
    rig.run_until(lambda: rig.app.phase is Phase.DONE)
    chars, _ = rig.screen()
    text = "\n".join("".join(map(chr, row)) for row in chars)
    assert "SEQUENCE" in text.replace(" ", "")[:] or "S E Q U E N C E" in text
    assert "[ R ] REPLAY" in text


def test_first_transformed_frame_matches_first_video_frame(rig):
    rig.step(Key.ENTER)
    rig.run_until(lambda: rig.app.phase is Phase.PLAYING)
    offx, offy = rig.app._offsets()
    chars, _ = rig.screen()
    got = (chars[:-1] != 32)[offy:offy + rig.app.rows, offx:offx + rig.app.cols]
    want = rig.app._mask(0)
    assert (got & want).sum() / (got | want).sum() > 0.95


def test_playback_tracks_the_video_silhouette(rig):
    """While playing, the characters on screen must form the frame for the current time."""
    rig.step(Key.ENTER)
    rig.run_until(lambda: rig.app.phase is Phase.PLAYING)
    ious = []
    while rig.app.phase is Phase.PLAYING:
        rig.step()
        offx, offy = rig.app._offsets()
        chars, _ = rig.screen()
        got = (chars[:-1] != 32)[offy:offy + rig.app.rows, offx:offx + rig.app.cols]
        idx = rig.app.timeline.frame_index(rig.app.seg.times, 0.0)
        want = rig.app._mask(idx)
        ious.append((got & want).sum() / max((got | want).sum(), 1))
    # a 0.1 s travel lag on a 20 cells/s sweep costs a few cells of overlap; this guards against gross errors
    assert np.mean(ious) > 0.7
    assert np.percentile(ious, 10) > 0.5


def test_playback_uses_each_frame_roughly_once_and_in_order(rig):
    rig.step(Key.ENTER)
    rig.run_until(lambda: rig.app.phase is Phase.PLAYING)
    seen = []
    while rig.app.phase is Phase.PLAYING:
        rig.step()
        seen.append(rig.app.frame_idx)
    assert seen == sorted(seen)
    assert seen[-1] == rig.app.seg.count - 1
    assert len(set(seen)) >= rig.app.seg.count - 5


def test_pause_freezes_everything_and_resume_continues(rig):
    rig.step(Key.ENTER)
    rig.run_until(lambda: rig.app.phase is Phase.PLAYING)
    rig.run_until(lambda: rig.app.frame_idx >= 8)
    rig.step(Key.SPACE)
    assert rig.app.paused
    frozen_idx, frozen_sim = rig.app.frame_idx, rig.app.sim_t
    frozen_screen = rig.screen()[0].copy()
    for _ in range(60):                                          # two seconds of wall time
        rig.step()
    assert rig.app.frame_idx == frozen_idx and rig.app.sim_t == frozen_sim
    assert np.array_equal(rig.screen()[0][:-1], frozen_screen[:-1])
    assert "PAUSED" in "".join(map(chr, rig.screen()[0][-1]))
    rig.step(Key.SPACE)
    assert not rig.app.paused
    rig.run_until(lambda: rig.app.frame_idx > frozen_idx + 3)
    assert rig.app.phase in (Phase.PLAYING, Phase.ENDING)


def test_pause_does_not_skip_video_time(rig):
    rig.step(Key.ENTER)
    rig.run_until(lambda: rig.app.phase is Phase.PLAYING)
    rig.run_until(lambda: rig.app.frame_idx >= 6)
    before = rig.app.timeline.source_time()
    rig.step(Key.SPACE)
    for _ in range(90):
        rig.step()
    rig.step(Key.SPACE)
    assert rig.app.timeline.source_time() - before < 0.15


def test_restart_during_playback_rewinds_to_first_frame(rig):
    rig.step(Key.ENTER)
    rig.run_until(lambda: rig.app.phase is Phase.PLAYING)
    rig.run_until(lambda: rig.app.frame_idx >= 20)
    rig.step(Key.RESTART)
    assert rig.app.phase is Phase.TRANSFORM and not rig.app.timeline.started
    rig.run_until(lambda: rig.app.phase is Phase.PLAYING)
    assert rig.app.timeline.elapsed() < 0.2
    rig.run_until(lambda: rig.app.phase is Phase.DONE)


def test_replay_from_the_end_screen(rig):
    rig.step(Key.ENTER)
    rig.run_until(lambda: rig.app.phase is Phase.DONE)
    rig.step(Key.RESTART)
    assert rig.app.phase is Phase.TRANSFORM
    rig.run_until(lambda: rig.app.phase is Phase.PLAYING)
    rig.run_until(lambda: rig.app.phase is Phase.DONE)
    rig.step(Key.ENTER)
    assert rig.app.phase is Phase.TRANSFORM


def test_end_screen_restores_the_source_code(rig):
    rig.step(Key.ENTER)
    rig.run_until(lambda: rig.app.phase is Phase.DONE)
    rig.step()
    from bad_apple import codegen
    chars, _ = rig.screen()
    want, _, _ = codegen.generate(80, 23, config.CODE_SEED)
    mask = want != 32
    msg_rows = slice(rig.app.canvas_h // 2 - 2, rig.app.canvas_h // 2 + 3)
    keep = mask.copy(); keep[msg_rows] = False
    assert (chars[:-1][keep] == want[keep]).mean() > 0.97


@pytest.mark.parametrize("key", [Key.ESCAPE, Key.QUIT])
def test_exit_keys(rig, key):
    rig.step(Key.ENTER)
    rig.run_until(lambda: rig.app.phase is Phase.PLAYING)
    rig.step(key)
    assert rig.app.quit


def test_loop_mode_replays_without_end_screen(segment, clock):
    r = Rig(segment, clock, loop=True)
    r.step(Key.ENTER)
    r.run_until(lambda: r.app.phase is Phase.PLAYING)
    r.run_until(lambda: r.app.frame_idx >= 25)
    r.run_until(lambda: r.app.frame_idx < 5)         # wrapped around
    assert r.app.phase is Phase.PLAYING


# ------------------------------------------------------------------- terminal size
def test_too_small_terminal_shows_message_and_pauses(rig):
    rig.step(Key.ENTER)
    rig.run_until(lambda: rig.app.phase is Phase.PLAYING)
    rig.run_until(lambda: rig.app.frame_idx >= 5)
    rig.size = (30, 8)
    rig.step()
    assert rig.app.too_small and rig.app.paused
    text = "\n".join("".join(map(chr, row)) for row in rig.screen()[0])
    assert "too small" in text and "Enlarge" in text
    for _ in range(20):
        rig.step()                                    # must not crash or scroll
    rig.size = (80, 24)
    rig.step()
    assert not rig.app.too_small
    rig.step(Key.SPACE)                               # user resumes
    assert not rig.app.paused
    rig.run_until(lambda: rig.app.phase is Phase.DONE)


def test_resize_rebuilds_layout_and_keeps_playing(rig):
    rig.step(Key.ENTER)
    rig.run_until(lambda: rig.app.phase is Phase.PLAYING)
    rig.run_until(lambda: rig.app.frame_idx >= 5)
    rig.size = (100, 30)
    rig.step()
    assert rig.screen()[0].shape == (30, 100)
    rig.step()
    offx, offy = rig.app._offsets()
    chars, _ = rig.screen()
    got = (chars[:-1] != 32)[offy:offy + rig.app.rows, offx:offx + rig.app.cols]
    want = rig.app._mask(rig.app.frame_idx)
    assert (got & want).sum() / max((got | want).sum(), 1) > 0.8
    rig.run_until(lambda: rig.app.phase is Phase.DONE)


def test_resize_while_idle_regenerates_the_code(rig):
    rig.step()
    rig.size = (100, 30)
    rig.step()
    chars, _ = rig.screen()
    assert chars.shape == (30, 100) and (chars[:-1] != 32).mean() > 0.5


def test_never_writes_outside_the_screen(rig):
    rig.size = (80, 24)
    rig.step(Key.ENTER)
    rig.run_until(lambda: rig.app.phase is Phase.DONE)
    import re
    for chunk in rig.out:
        for r, c in re.findall(rb"\x1b\[(\d+);(\d+)H", chunk):
            assert 1 <= int(r) <= 24 and 1 <= int(c) <= 80


def test_differential_rendering_only_repaints_changes(rig):
    rig.step()                                           # first frame paints the whole screen
    first = len(rig.out[0])
    for _ in range(5):
        rig.step()
    later = [len(b) for b in rig.out[1:]]
    assert first > 5000
    assert max(later) < 0.2 * first                      # idle shimmer touches only a few rows


def test_paused_screen_produces_no_output(rig):
    rig.step(Key.ENTER)
    rig.run_until(lambda: rig.app.phase is Phase.PLAYING)
    rig.step(Key.SPACE)
    rig.step()
    n = len(rig.out)
    for _ in range(10):
        rig.step()
    assert len(rig.out) == n                             # nothing changed => nothing written


# -------------------------------------------------------------------------- audio
def test_audio_and_video_start_together(segment, clock):
    audio = FakeAudio(clock, latency=0.11)
    r = Rig(segment, clock, audio=audio)
    r.step(Key.ENTER)
    r.run_until(lambda: r.app.phase is Phase.PREROLL)
    assert audio.calls[-1] == "start" and audio.calls.count("start") == 1
    r.run_until(lambda: r.app.phase is Phase.PLAYING)
    # the timeline origin is the instant the audio became audible, not the instant it was spawned
    assert r.app.timeline._origin == pytest.approx(audio.started_at)
    assert r.app.stats["audio_latency"] == pytest.approx(0.11)
    assert r.app.timeline.elapsed() < 2 * DT


def test_pause_resume_restart_propagate_to_audio(segment, clock):
    audio = FakeAudio(clock)
    r = Rig(segment, clock, audio=audio)
    r.step(Key.ENTER)
    r.run_until(lambda: r.app.phase is Phase.PLAYING)
    r.step(Key.SPACE); r.step(Key.SPACE)
    assert audio.calls[-2] == "pause" and audio.calls[-1].startswith("resume:")
    r.step(Key.RESTART)
    assert audio.calls[-1] == "stop"
    r.run_until(lambda: r.app.phase is Phase.PLAYING)
    assert audio.calls.count("start") == 2
    r.step(Key.ESCAPE)
    assert r.app.quit


def test_audio_is_stopped_when_the_segment_ends(segment, clock):
    audio = FakeAudio(clock)
    r = Rig(segment, clock, audio=audio)
    r.step(Key.ENTER)
    r.run_until(lambda: r.app.phase is Phase.DONE)
    assert audio.calls[-1] == "stop"


def test_audio_failure_does_not_stop_the_video(segment, clock):
    audio = FakeAudio(clock, latency=99)
    r = Rig(segment, clock, audio=audio)
    r.step(Key.ENTER)
    r.run_until(lambda: r.app.phase is Phase.PREROLL)
    audio.failed = True
    r.run_until(lambda: r.app.phase is Phase.PLAYING)
    assert r.app.audio is None and "audio error: boom" in r.app.audio_failed_note
    r.run_until(lambda: r.app.phase is Phase.DONE)


def test_missing_audio_plays_silently(segment, clock):
    r = Rig(segment, clock, audio=None)
    r.step(Key.ENTER)
    r.run_until(lambda: r.app.phase is Phase.DONE)


def test_run_loop_paces_and_exits(segment, clock):
    """run(): deadline-based scheduling, quits on ESC, never drifts."""
    polls = []
    script = iter([[], [Key.ENTER]] + [[]] * 40 + [[Key.ESCAPE]])

    def poll(timeout):
        polls.append(timeout)
        clock.advance(timeout)             # sleeping == advancing the fake clock
        return next(script)

    app = App(segment, lambda: (80, 24), lambda b: None, poll, None, "", clock=clock)
    app.run()
    assert app.quit and app.phase is Phase.TRANSFORM
    assert all(0 <= t <= 1 / 30 + 1e-9 for t in polls)
    assert app.stats["late"] == 0
    # 44 frames at 30 fps -> ~1.47 s of wall time, with no accumulated drift
    assert app.sim_t == pytest.approx(len(polls) / 30, abs=0.1)


def test_run_loop_drops_ticks_instead_of_drifting(segment, clock):
    n = {"i": 0}

    def poll(timeout):
        n["i"] += 1
        clock.advance(timeout)
        if n["i"] == 5:
            clock.advance(0.5)             # a long stall (e.g. terminal blocked)
        return [Key.ESCAPE] if n["i"] > 10 else []

    app = App(segment, lambda: (80, 24), lambda b: None, poll, None, "", clock=clock)
    app.run()
    assert app.stats["late"] == 1


def test_resume_realigns_video_to_the_restarted_audio(segment, clock):
    """The audio restarts at the paused offset ~latency later; video must wait for it, not run ahead."""
    audio = FakeAudio(clock, latency=0.12)
    r = Rig(segment, clock, audio=audio)
    r.step(Key.ENTER)
    r.run_until(lambda: r.app.phase is Phase.PLAYING)
    r.run_until(lambda: r.app.timeline.elapsed() > 0.5)
    r.step(Key.SPACE)
    pos = r.app._pause_pos
    for _ in range(45):
        r.step()                                         # 1.5 s paused
    assert audio.calls[-1] == "pause"
    r.step(Key.SPACE)
    assert audio.calls[-1] == f"resume:{pos:.2f}"
    assert r.app.timeline.paused                         # video holds until the audio is audible
    held = r.app.timeline.elapsed()
    r.step()
    assert r.app.timeline.elapsed() == pytest.approx(held)
    r.run_until(lambda: not r.app.timeline.paused)
    assert r.app.timeline.elapsed() == pytest.approx(pos, abs=2 * DT)
    t = r.app.timeline.elapsed()
    for _ in range(10):
        r.step()
    assert r.app.timeline.elapsed() == pytest.approx(t + 10 * DT, abs=1e-6)


def test_resume_when_audio_cannot_restart_keeps_playing(segment, clock):
    audio = FakeAudio(clock)
    r = Rig(segment, clock, audio=audio)
    r.step(Key.ENTER)
    r.run_until(lambda: r.app.phase is Phase.PLAYING)
    r.step(Key.SPACE)
    audio.resume = lambda off: (_ for _ in ()).throw(RuntimeError("no device"))
    r.step(Key.SPACE)
    assert r.app.audio is None and "no device" in r.app.audio_failed_note
    assert r.app.timeline.running
    r.run_until(lambda: r.app.phase is Phase.DONE)


def test_pause_during_preroll_restarts_audio_on_resume(segment, clock):
    audio = FakeAudio(clock, latency=0.5)
    r = Rig(segment, clock, audio=audio)
    r.step(Key.ENTER)
    r.run_until(lambda: r.app.phase is Phase.PREROLL)
    r.step(Key.SPACE)
    assert audio.calls[-1] == "pause" and r.app.phase is Phase.PREROLL
    r.step(Key.SPACE)
    assert audio.calls.count("start") == 2
    r.run_until(lambda: r.app.phase is Phase.DONE)
