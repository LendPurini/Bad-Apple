"""The whole video plays: from t=0 to the real end, with the real audio length.  Nothing is hardcoded."""
import re
import wave
from pathlib import Path

import numpy as np
import pytest

from bad_apple import config
from bad_apple import video_processor as vp
from bad_apple.animation import App, Phase
from bad_apple.audio import extract_segment_audio
from bad_apple.input_handler import Key
from test_animation import DT, Rig

ROOT = Path(__file__).resolve().parent.parent
REAL = config.SOURCE_VIDEO
needs_real = pytest.mark.skipif(not REAL.exists(), reason="real video not present")


# ------------------------------------------------------- no restriction left in the code
def test_no_old_timestamp_or_duration_restriction_anywhere_in_the_source():
    offenders = []
    for py in [*ROOT.glob("*.py"), *(ROOT / "src" / "bad_apple").glob("*.py")]:
        text = py.read_text()
        for pat in (r"215\.4", r"217\.1", r"SEGMENT_START", r"SEGMENT_END", r"SEGMENT_MODE", r"INVERT\b"):
            for m in re.finditer(pat, text):
                offenders.append(f"{py.name}: {pat} @ {text[:m.start()].count(chr(10)) + 1}")
    assert offenders == [], offenders


def test_default_range_comes_from_the_file_not_from_a_constant(synth_video):
    info = vp.probe(synth_video)
    assert vp.resolve_range(info) == (0.0, info.duration)
    assert info.duration == pytest.approx(3.0, abs=0.1)
    assert vp.resolve_range(info, 1.0) == (1.0, info.duration)            # trimming is opt-in
    assert vp.resolve_range(info, None, 2.0) == (0.0, 2.0)
    with pytest.raises(ValueError):
        vp.resolve_range(info, 5.0, None)


# ------------------------------------------------------------------- frames, all of them
def test_every_frame_of_the_file_is_in_the_store_in_order(synth_video, store):
    info = vp.probe(synth_video)
    assert store.count == round(info.duration * info.fps) == 90
    assert store.times[0] == 0.0
    assert np.all(np.diff(store.times) == pytest.approx(1 / 30))
    assert store.times[-1] == pytest.approx(info.duration - 1 / 30, abs=1 / 30)


def test_frames_from_start_middle_and_end_are_processed_and_differ(store):
    first, mid, last = (store.bits(i) for i in (0, store.count // 2, store.count - 1))
    cx = [np.argwhere(b)[:, 1].mean() for b in (first, mid, last)]
    assert cx[0] < cx[1] < cx[2]                                          # the square keeps sweeping to the end
    assert cx[2] > 0.7 * store.bits(0).shape[1]
    assert np.argwhere(last).size > 0                                     # the final frame has content


def test_audio_covers_the_whole_clip_not_a_segment(synth_video, tmp_path):
    info = vp.probe(synth_video)
    wav = extract_segment_audio(synth_video, 0.0, info.duration, tmp_path / "full.wav")
    with wave.open(str(wav)) as w:
        assert w.getnframes() / w.getframerate() == pytest.approx(info.audio_duration, abs=0.1)
        assert w.getnframes() / w.getframerate() > 2.5                    # far beyond "about two seconds"


# ----------------------------------------------------------- the App plays all of it
def test_playback_runs_from_frame_zero_to_the_last_frame_and_lasts_the_full_duration(store, clock):
    r = Rig(store, clock)
    r.step(Key.ENTER)
    r.run_until(lambda: r.app.phase is Phase.PLAYING)
    seen, steps = [], 0
    while r.app.phase is Phase.PLAYING:
        r.step()
        steps += 1
        seen.append(r.app.frame_idx)
    assert seen[0] <= 4 and seen[-1] == store.count - 1
    assert seen == sorted(seen)
    assert steps * DT == pytest.approx(store.duration, abs=0.3)           # ~3 s of playback, not ~2 s or 0.1 s
    assert r.app.timeline.source_time() == pytest.approx(store.duration)  # timeline runs to the file's real end


def test_last_frame_is_actually_rendered(store, clock):
    r = Rig(store, clock)
    r.step(Key.ENTER)
    r.run_until(lambda: r.app.phase is Phase.ENDING)
    for _ in range(8):
        r.step()
    off_x, off_y = r.app._offsets()
    got = (r.screen()[0][:-1] != 32)[off_y:off_y + r.app.rows, off_x:off_x + r.app.cols]
    want = r.app._mask(store.count - 1)
    assert want.any()
    assert (got & want).sum() / (got | want).sum() > 0.8


def test_progress_counter_reaches_the_final_frame_number(store, clock):
    r = Rig(store, clock)
    r.step(Key.ENTER)
    r.run_until(lambda: r.app.phase is Phase.PLAYING)
    r.run_until(lambda: r.app.timeline.elapsed() > store.duration - 0.2)
    text = "".join(map(chr, r.screen()[0][-1]))
    assert f"/{store.count}" in text


# ------------------------------------------------------------------- the real video
@needs_real
def test_real_video_store_has_every_frame_ffprobe_reports():
    info = vp.probe(REAL)
    spec = vp.SegmentSpec(REAL, 0.0, info.duration, config.THRESHOLD, config.FPS, config.SOURCE_CROP,
                          config.CACHE_WIDTH, info.width, info.height)
    st = vp.build_store(spec, config.CACHE_DIR)                           # cached after the first run
    try:
        assert info.video_frames == 6572 and st.count == info.video_frames
        assert st.times[0] == 0 and np.all(np.diff(st.times) > 0)
        assert abs((st.times[-1] + 1 / info.fps) - info.video_duration) < 1 / info.fps
        assert st.duration == pytest.approx(info.duration)
        assert st.duration > 200                                          # the whole 3m39s, not a 2 s segment
    finally:
        st.close()


@needs_real
def test_real_video_late_frames_are_processed_and_have_content():
    info = vp.probe(REAL)
    spec = vp.SegmentSpec(REAL, 0.0, info.duration, config.THRESHOLD, config.FPS, config.SOURCE_CROP,
                          config.CACHE_WIDTH, info.width, info.height)
    st = vp.build_store(spec, config.CACHE_DIR)
    try:
        n = st.count
        # content exists in every quarter of the timeline (not just the old 2 s segment around 215-217 s)
        for q in range(4):
            seg = st.coverage[q * n // 4:(q + 1) * n // 4]
            assert ((seg > 0.02) & (seg < 0.98)).sum() > 100, f"quarter {q} looks empty"
        # frames at 10 %, 50 %, 90 % and the last frame can be turned into masks at several terminal sizes
        for frac in (0.0, 0.1, 0.5, 0.9, 1.0):
            i = min(n - 1, int(frac * n))
            for cols, rows in ((80, 20), (236, 59)):
                assert st.mask(i, cols, rows).shape == (rows, cols)
        masks = [st.mask(int(f * (n - 1)), 150, 38) for f in (0.2, 0.4, 0.6, 0.8)]
        assert all(m.any() for m in masks)
        assert len({m.tobytes() for m in masks}) == 4                     # different frames, not one repeated
        assert st.mask(n - 1, 100, 25).shape == (25, 100)
    finally:
        st.close()


@needs_real
def test_real_audio_spans_the_whole_video(tmp_path):
    info = vp.probe(REAL)
    wav = extract_segment_audio(REAL, 0.0, info.duration, tmp_path / "full.wav")
    with wave.open(str(wav)) as w:
        rate, n = w.getframerate(), w.getnframes()
        assert n / rate == pytest.approx(info.audio_duration, abs=0.15)
        for label, t in (("start", 5.0), ("middle", 110.0), ("late", 200.0)):
            w.setpos(int(t * rate))
            pcm = np.frombuffer(w.readframes(rate), "<i2").astype(float)
            assert np.sqrt((pcm ** 2).mean()) > 50, f"audio is silent at the {label} ({t}s)"
