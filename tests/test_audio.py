import os
import shutil
import subprocess
import time
import wave

import pytest

from bad_apple.audio import AudioError, AudioPlayer, extract_segment_audio

pytestmark = pytest.mark.skipif(not shutil.which("ffplay"), reason="ffplay not installed")


def state(pid: int) -> str:
    r = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
    return r.stdout.strip()


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return state(pid) not in ("", "Z")


def wait_for(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def player(tone_wav):
    p = AudioPlayer(tone_wav, volume=0)       # volume 0: tests are silent
    yield p
    p.stop()


# -------------------------------------------------------------------- extraction
def test_extract_segment_audio_duration_and_format(synth_video, tmp_path):
    out = extract_segment_audio(synth_video, 1.0, 2.0, tmp_path / "seg.wav")
    with wave.open(str(out)) as w:
        assert w.getframerate() == 44100 and w.getnchannels() == 2
        assert w.getnframes() / w.getframerate() == pytest.approx(1.0, abs=0.05)


def test_extract_uses_the_requested_interval(synth_video, tmp_path):
    a = extract_segment_audio(synth_video, 0.0, 0.5, tmp_path / "a.wav")
    b = extract_segment_audio(synth_video, 1.5, 2.0, tmp_path / "b.wav")
    with wave.open(str(a)) as w:
        assert w.getnframes() / 44100 == pytest.approx(0.5, abs=0.05)
    with wave.open(str(b)) as w:
        assert w.getnframes() / 44100 == pytest.approx(0.5, abs=0.05)


def test_extract_is_cached(synth_video, tmp_path):
    out = tmp_path / "seg.wav"
    extract_segment_audio(synth_video, 0.0, 1.0, out)
    m = out.stat().st_mtime_ns
    extract_segment_audio(synth_video, 0.0, 1.0, out)
    assert out.stat().st_mtime_ns == m


def test_extract_from_video_without_audio_fails_cleanly(synth_silent_video, tmp_path):
    with pytest.raises(AudioError):
        extract_segment_audio(synth_silent_video, 0.0, 1.0, tmp_path / "x.wav")
    assert not (tmp_path / "x.wav").exists()


def test_extract_bad_interval(synth_video, tmp_path):
    with pytest.raises(AudioError):
        extract_segment_audio(synth_video, 2.0, 1.0, tmp_path / "x.wav")


# ---------------------------------------------------------------------- playback
def test_start_and_natural_finish(player):
    player.start()
    assert player.alive and player.proc.pid
    assert wait_for(lambda: player.started_at is not None), "ffplay never reported output"
    assert 0 < player.startup_latency() < 2.0
    assert wait_for(lambda: not player.alive, timeout=6)
    assert not player.failed


def test_stop_kills_the_process(player):
    player.start()
    pid = player.proc.pid
    assert alive(pid)
    player.stop()
    assert wait_for(lambda: not alive(pid))
    assert not player.alive and player.proc is None


def test_audible_origin_comes_from_ffplays_audio_clock(player):
    """started_at is when media time 0 became audible: ~0.2-0.4 s after spawn (device buffer), not the
    ~0.1 s at which ffplay first prints anything."""
    player.start()
    assert wait_for(lambda: player.started_at is not None)
    assert 0.12 < player.startup_latency() < 0.8
    assert wait_for(lambda: (player.clock_pos or 0) > 0.2)
    wall_elapsed = player.clock_wall - player.started_at
    assert player.clock_pos == pytest.approx(wall_elapsed, abs=0.08)       # the clock tracks the origin


def test_resume_offset_is_part_of_the_audible_origin(tmp_path):
    from conftest import make_tone_wav
    p = AudioPlayer(make_tone_wav(tmp_path / "t.wav", seconds=4.0), volume=0)
    try:
        p.resume(2.0)
        assert wait_for(lambda: p.started_at is not None)
        assert wait_for(lambda: (p.clock_pos or 0) > 2.2)
        assert p.clock_pos == pytest.approx(2.0 + (p.clock_wall - p.started_at), abs=0.08)
    finally:
        p.stop()


def test_stop_is_fast_enough_not_to_stall_the_render_loop(player):
    player.start()
    assert wait_for(lambda: player.started_at is not None)
    t = time.monotonic()
    player.stop()
    assert time.monotonic() - t < 0.1          # SIGTERM took ~250 ms; this runs inside the 33 ms frame loop


def test_stop_without_start_is_harmless(player):
    player.stop()
    player.stop()


def test_pause_silences_and_resume_respawns_at_the_offset(player):
    player.start()
    pid = player.proc.pid
    assert wait_for(lambda: player.started_at is not None)
    player.pause()
    assert player.paused and wait_for(lambda: not alive(pid))      # really silent, not just SIGSTOPped
    time.sleep(0.2)
    assert not player.alive
    player.resume(1.0)
    assert not player.paused and player.alive and player.proc.pid != pid
    assert "-ss" in player.proc.args and "1.000" in player.proc.args
    assert wait_for(lambda: player.started_at is not None)


def test_pause_does_not_make_the_audio_skip(tmp_path):
    """Regression: SIGSTOP/SIGCONT made ffplay skip ~the whole pause length of audio on resume."""
    from conftest import make_tone_wav
    wav = make_tone_wav(tmp_path / "t.wav", seconds=3.0)
    p = AudioPlayer(wav, volume=0)
    try:
        p.start()
        assert wait_for(lambda: p.started_at is not None)
        time.sleep(0.5)
        p.pause()
        time.sleep(1.2)                                   # a long pause
        t_resume = time.monotonic()
        p.resume(0.6)                                     # 0.6 s of the 3 s were played
        assert wait_for(lambda: not p.alive, timeout=6)
        played = time.monotonic() - t_resume
        assert played == pytest.approx(3.0 - 0.6, abs=0.5), f"played {played:.2f}s after resume"
    finally:
        p.stop()


def test_stop_while_paused_is_harmless(player):
    player.start()
    pid = player.proc.pid
    player.pause()
    player.stop()
    assert wait_for(lambda: not alive(pid))


def test_restart_replaces_the_process(player):
    player.start()
    first = player.proc.pid
    player.start()
    second = player.proc.pid
    assert first != second
    assert wait_for(lambda: not alive(first))
    assert alive(second)
    assert player.started_at is None or player.started_at >= player.spawned_at


def test_no_orphans_after_many_cycles(tone_wav):
    p = AudioPlayer(tone_wav, volume=0)
    pids = []
    for _ in range(4):
        p.start()
        pids.append(p.proc.pid)
        p.pause()
        p.resume(0.0)
    p.stop()
    assert wait_for(lambda: not any(alive(x) for x in pids))


def test_missing_ffplay_raises(tone_wav):
    p = AudioPlayer(tone_wav, ffplay="/nonexistent/ffplay")
    with pytest.raises(AudioError, match="ffplay"):
        p.start()
    assert not p.alive


def test_missing_wav_raises(tmp_path):
    with pytest.raises(AudioError, match="missing"):
        AudioPlayer(tmp_path / "no.wav").start()


def test_playback_failure_is_detected(tmp_path):
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio at all" * 50)
    p = AudioPlayer(bad, volume=0)
    p.start()
    assert wait_for(lambda: p.failed, timeout=5)
    assert "Invalid data" in p.error_text() or "bad.wav" in p.error_text()
    p.stop()
