import numpy as np
import pytest

from bad_apple.animation import Timeline


@pytest.fixture
def tl(clock):
    return Timeline(segment_start=215.4, duration=2.0, clock=clock)


def test_not_started(tl):
    assert not tl.started and tl.elapsed() == 0.0 and not tl.finished


def test_source_time_has_segment_offset(tl, clock):
    tl.start()
    clock.advance(0.5)
    assert tl.elapsed() == pytest.approx(0.5)
    assert tl.source_time() == pytest.approx(215.9)


def test_source_time_is_clamped_to_the_segment(tl, clock):
    tl.start()
    clock.advance(9)
    assert tl.source_time() == pytest.approx(217.4)
    assert tl.finished


def test_pause_freezes_and_resume_continues(tl, clock):
    tl.start()
    clock.advance(0.4)
    tl.pause()
    clock.advance(5.0)                    # a long pause must not count
    assert tl.elapsed() == pytest.approx(0.4)
    assert tl.paused and not tl.running
    tl.resume()
    clock.advance(0.1)
    assert tl.elapsed() == pytest.approx(0.5)


def test_restart_returns_to_segment_start(tl, clock):
    tl.start()
    clock.advance(1.2)
    tl.restart()
    assert tl.elapsed() == pytest.approx(0.0)
    assert tl.source_time() == pytest.approx(215.4)


def test_scheduled_start_gives_negative_elapsed(tl, clock):
    tl.start(at=clock() + 0.12)           # audio becomes audible in 120 ms
    assert tl.elapsed() == pytest.approx(-0.12)
    assert tl.source_time() == pytest.approx(215.4)
    clock.advance(0.22)
    assert tl.elapsed() == pytest.approx(0.10)


def test_frame_index_uses_presentation_times(tl, clock):
    times = np.array([0.0, 0.1, 0.25, 0.5, 1.0])      # variable frame rate
    tl.start()
    for dt in (0.0, 0.09, 0.01, 0.16, 0.3, 0.9):
        clock.advance(dt)
        want = int(np.searchsorted(times, tl.elapsed(), side="right")) - 1
        assert tl.frame_index(times) == min(max(want, 0), 4)
    assert tl.frame_index(times, lookahead=10) == 4
    tl.restart()
    assert tl.frame_index(times) == 0


def test_frame_index_lookahead(tl, clock):
    times = np.arange(0, 2, 1 / 30)
    tl.start()
    clock.advance(0.5)
    assert tl.frame_index(times) == 15
    assert tl.frame_index(times, lookahead=0.1) == 18


def test_resume_at_a_later_instant_holds_the_position(tl, clock):
    """Used when audio restarts ~100 ms after resume: elapsed stays put until that instant."""
    tl.start()
    clock.advance(0.7)
    tl.pause()
    clock.advance(3.0)
    audio_audible_at = clock() + 0.1
    tl.resume(at=audio_audible_at)
    assert tl.elapsed() == pytest.approx(0.7 - 0.1)          # not yet audible: slightly before the pause point
    clock.advance(0.1)
    assert tl.elapsed() == pytest.approx(0.7)
    clock.advance(0.25)
    assert tl.elapsed() == pytest.approx(0.95)
