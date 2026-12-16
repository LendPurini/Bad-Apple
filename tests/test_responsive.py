"""Responsive rendering: fits any terminal, keeps aspect, survives resizing mid-playback."""
import numpy as np
import pytest

from bad_apple import config
from bad_apple.animation import App, Phase
from bad_apple.input_handler import Key
from test_animation import DT, FakeAudio, Rig

SIZES = [(80, 24), (120, 40), (150, 46), (200, 60), (236, 62), (320, 90), (400, 120)]


def drawn(rig):
    r = rig.app
    ox, oy = r._offsets()
    chars = rig.screen()[0]
    return (chars[:-1] != 32)[oy:oy + r.rows, ox:ox + r.cols], ox, oy


def play_to(rig, frame):
    rig.step(Key.ENTER)
    rig.run_until(lambda: rig.app.phase is Phase.PLAYING)
    rig.run_until(lambda: rig.app.frame_idx >= frame)
    for _ in range(12):
        rig.step()


@pytest.mark.parametrize("w,h", SIZES)
def test_layout_fits_preserves_aspect_and_is_centred(store, clock, w, h):
    rig = Rig(store, clock, size=(w, h))
    play_to(rig, 30)
    a = rig.app
    assert 1 <= a.cols <= w and 1 <= a.rows <= h - 1
    assert (a.cols * config.CHAR_ASPECT) / a.rows == pytest.approx(2.0, rel=0.08)      # synthetic clip is 2:1
    ox, oy = a._offsets()
    assert ox >= 0 and oy >= 0 and ox + a.cols <= w and oy + a.rows <= h - 1
    assert abs(ox - (w - a.cols - ox)) <= 1 and abs(oy - (h - 1 - a.rows - oy)) <= 1  # centred
    assert a.cols == w or a.rows == h - 1                                             # uses all the space it can
    assert rig.screen()[0].shape == (h, w)
    g, _, _ = drawn(rig)
    want = a._mask(a.frame_idx)
    assert (g & want).sum() / max((g | want).sum(), 1) > 0.5   # layout test; tracking fidelity is tested elsewhere


def test_bigger_terminals_get_more_detail(store, clock):
    cells = []
    for w, h in SIZES:
        rig = Rig(store, clock, size=(w, h))
        rig.step()
        cells.append(rig.app.cols * rig.app.rows)
    assert cells == sorted(cells) and len(set(cells)) == len(cells)
    assert cells[-1] > 10 * cells[0]


def test_cell_aspect_changes_the_raster(store, clock):
    rig = Rig(store, clock, size=(200, 60))
    rig.app.cell_aspect_fn = lambda: 0.4
    rig.app._handle_resize(200, 60)
    narrow = (rig.app.cols, rig.app.rows)
    rig.app.cell_aspect_fn = lambda: 0.6
    rig.app._handle_resize(200, 60)
    wide = (rig.app.cols, rig.app.rows)
    assert narrow[0] > wide[0]
    assert narrow[0] * 0.4 / narrow[1] == pytest.approx(2.0, rel=0.06)
    assert wide[0] * 0.6 / wide[1] == pytest.approx(2.0, rel=0.06)


def test_opening_screen_adapts_while_waiting_for_enter(store, clock):
    rig = Rig(store, clock, size=(120, 40))
    rig.step()
    for w, h in [(200, 60), (80, 24), (150, 46)]:
        rig.size = (w, h)
        rig.step()
        chars = rig.screen()[0]
        assert chars.shape == (h, w) and rig.app.phase is Phase.IDLE
        assert (chars[:-1] != 32).mean() > 0.5                                    # still dense, fills the new size
        assert "[ ENTER ] EXECUTE" in "".join(map(chr, chars[-1]))
    rig.step(Key.ENTER)
    assert rig.app.phase is Phase.TRANSFORM


# ---------------------------------------------------------------- resizing during playback
def test_resize_sequence_never_restarts_video_or_audio(store, clock):
    audio = FakeAudio(clock, latency=0.1)
    rig = Rig(store, clock, size=(120, 40), audio=audio)
    play_to(rig, 15)
    a = rig.app
    calls_before = list(audio.calls)
    origin = a.timeline._origin
    last_idx, last_elapsed = a.frame_idx, a.timeline.elapsed()

    for size in [(200, 60), (80, 24), (160, 50)]:
        rig.size = size
        rig.step()
        assert a.stats["resizes"] >= 1
        assert audio.calls == calls_before                      # not restarted, not paused, not stopped
        assert a.timeline._origin == origin                     # the playback clock was not touched
        assert a.timeline.elapsed() >= last_elapsed             # ... and did not jump back
        assert a.frame_idx >= last_idx
        assert a.phase is Phase.PLAYING and not a.paused
        for _ in range(6):
            rig.step()
        g, ox, oy = drawn(rig)
        want = a._mask(a.frame_idx)
        assert g.shape == want.shape == (a.rows, a.cols)
        assert (g & want).sum() / max((g | want).sum(), 1) > 0.6   # the CURRENT frame is shown at the new size
        assert rig.screen()[0].shape == (size[1], size[0])
        last_idx, last_elapsed = a.frame_idx, a.timeline.elapsed()
    assert a.stats["resizes"] == 3
    rig.run_until(lambda: a.phase is Phase.DONE)               # and the video still plays to its end
    assert audio.calls.count("start") == 1


def test_resize_keeps_the_current_video_timestamp(store, clock):
    rig = Rig(store, clock, size=(120, 40))
    play_to(rig, 20)
    t_before = rig.app.timeline.source_time()
    rig.size = (200, 60)
    rig.step()
    assert rig.app.timeline.source_time() == pytest.approx(t_before + DT, abs=1e-6)


def test_particle_coordinates_stay_valid_after_many_resizes(store, clock):
    rig = Rig(store, clock, size=(120, 40))
    play_to(rig, 25)
    sizes = [(200, 60), (80, 24), (160, 50), (120, 40), (236, 62), (90, 30)] * 4
    for w, h in sizes:
        rig.size = (w, h)
        rig.step()
        ps = rig.app.ps
        vis = ps.alpha > 0.06
        assert (ps.x[vis] >= -0.5).all() and (ps.x[vis] <= w - 0.5).all()
        assert (ps.y[vis] >= -0.5).all() and (ps.y[vis] <= h - 1.5).all()
        assert np.isfinite(ps.x).all() and np.isfinite(ps.y).all()


def test_repeated_resizing_leaves_no_visual_drift(store, clock):
    """After many resizes the picture equals what a fresh app shows at that size (rebuilt from source)."""
    fresh = Rig(store, clock, size=(150, 46))
    play_to(fresh, 25)
    idx = fresh.app.frame_idx

    rig = Rig(store, clock, size=(150, 46))
    play_to(rig, 25)
    for w, h in [(200, 60), (80, 24)] * 15 + [(150, 46)]:
        rig.size = (w, h)
        rig.step()
    for _ in range(15):
        rig.step()
    assert (rig.app.cols, rig.app.rows) == (fresh.app.cols, fresh.app.rows)      # no shrinking / growing
    assert rig.app._offsets() == fresh.app._offsets()
    g, _, _ = drawn(rig)
    want = rig.app._mask(rig.app.frame_idx)
    assert (g & want).sum() / max((g | want).sum(), 1) > 0.6
    assert rig.app.ps.n == fresh.app.ps.n or abs(rig.app.ps.n - fresh.app.ps.n) < 80
    assert idx <= rig.app.frame_idx


def test_resize_while_paused_stays_paused_and_resumes_without_skipping(store, clock):
    audio = FakeAudio(clock)
    rig = Rig(store, clock, size=(120, 40), audio=audio)
    play_to(rig, 20)
    rig.step(Key.SPACE)
    pos = rig.app._pause_pos
    for size in [(200, 60), (100, 30)]:
        rig.size = size
        for _ in range(5):
            rig.step()
        assert rig.app.paused and rig.app.timeline.paused
        assert rig.screen()[0].shape == (size[1], size[0])
        g, _, _ = drawn(rig)
        assert g.any()                                           # the paused frame is still drawn at the new size
    assert audio.calls.count("pause") == 1 and audio.calls.count("start") == 1
    rig.step(Key.SPACE)
    assert audio.calls[-1] == f"resume:{pos:.2f}"
    rig.run_until(lambda: not rig.app.timeline.paused)
    assert rig.app.timeline.elapsed() == pytest.approx(pos, abs=2 * DT)


def test_resize_during_the_transformation_still_completes_it(store, clock):
    rig = Rig(store, clock, size=(120, 40))
    rig.step(Key.ENTER)
    for _ in range(25):
        rig.step()
    rig.size = (200, 60)
    rig.step()
    rig.run_until(lambda: rig.app.phase is Phase.PLAYING)
    assert rig.app.cols == min(200, 4 * 59) or rig.app.cols <= 200
    rig.run_until(lambda: rig.app.phase is Phase.DONE)


def test_small_then_large_terminal_round_trip(store, clock):
    rig = Rig(store, clock, size=(120, 40))
    play_to(rig, 20)
    rig.size = (30, 8)
    rig.step()
    assert rig.app.too_small and rig.app.paused
    for _ in range(10):
        rig.step()                                              # message only, no crash, no scrolling
    rig.size = (236, 62)
    rig.step()
    assert not rig.app.too_small
    assert rig.app.cols > 100
    rig.step(Key.SPACE)
    rig.run_until(lambda: rig.app.phase is Phase.DONE)


@pytest.mark.parametrize("w,h", [(40, 11), (41, 12), (60, 12), (500, 130)])
def test_extreme_sizes_do_not_crash(store, clock, w, h):
    rig = Rig(store, clock, size=(w, h))
    rig.step(Key.ENTER)
    rig.run_until(lambda: rig.app.phase is Phase.DONE)
    import re
    for chunk in rig.out:
        for r, c in re.findall(rb"\x1b\[(\d+);(\d+)H", chunk):
            assert 1 <= int(r) <= h and 1 <= int(c) <= w


def test_restart_after_resize_replays_from_zero_at_the_new_size(store, clock):
    audio = FakeAudio(clock)
    rig = Rig(store, clock, size=(120, 40), audio=audio)
    play_to(rig, 30)
    rig.size = (200, 60)
    rig.step()
    rig.step(Key.RESTART)
    assert audio.calls[-1] == "stop"
    rig.run_until(lambda: rig.app.phase is Phase.PLAYING)
    assert rig.app.timeline.elapsed() < 0.2
    assert audio.calls.count("start") == 2
    assert rig.screen()[0].shape == (60, 200)
