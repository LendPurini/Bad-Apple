import json
import os
import shutil

import cv2
import numpy as np
import pytest

from bad_apple import config
from bad_apple import video_processor as vp


# ------------------------------------------------------------------ metadata
def test_probe_reports_streams(synth_video):
    info = vp.probe(synth_video)
    assert (info.width, info.height) == (160, 80)
    assert info.fps == pytest.approx(30)
    assert info.duration == pytest.approx(3.0, abs=0.1)
    assert info.video_codec == "h264"
    assert info.has_audio and info.audio_codec == "aac"
    assert info.audio_sample_rate == 44100 and info.audio_channels == 2


def test_probe_video_without_audio(synth_silent_video):
    info = vp.probe(synth_silent_video)
    assert not info.has_audio and info.audio_sample_rate is None


def test_probe_missing_file(tmp_path):
    with pytest.raises(vp.MediaError, match="not found"):
        vp.probe(tmp_path / "nope.mp4")


def test_probe_corrupt_file(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"this is not a video" * 100)
    with pytest.raises(vp.MediaError):
        vp.probe(bad)


# ------------------------------------------------------------ geometry / masks
def test_grayscale_resize_threshold():
    gray = np.zeros((40, 80), np.uint8)
    gray[:, 40:] = 255                                  # right half white
    m = vp.to_mask(gray, 20, 10, threshold=128)
    assert m.shape == (10, 20) and m.dtype == bool
    assert not m[:, :10].any() and m[:, 10:].all()
    gray[:, :40] = 100
    assert not vp.to_mask(gray, 20, 10, 128)[:, :10].any()
    assert vp.to_mask(gray, 20, 10, 90)[:, :10].all()  # threshold is honoured


def test_decode_gray_frames(synth_video):
    frames = list(vp.decode_gray(synth_video, 0.0, 1.0, 80, 40, 30))
    assert len(frames) == 30
    assert frames[0].shape == (40, 80) and frames[0].dtype == np.uint8
    # the white square sweeps right: bright centroid moves monotonically
    cx = [np.argwhere(f > 128)[:, 1].mean() for f in frames[::5]]
    assert all(b > a for a, b in zip(cx, cx[1:]))


def test_decode_respects_segment_offset(synth_video):
    """Frames from t=1.0 must show the square where it is at t=1.0 (x = 40 px of 160 => col 20 of 80)."""
    f = next(vp.decode_gray(synth_video, 1.0, 0.2, 80, 40, 30))
    left = np.argwhere(f > 128)[:, 1].min()
    assert 17 <= left <= 24


def test_decode_crop(synth_video):
    """At t=0 the square sits at x=0..30 of 160: visible in the left-half crop, absent from the right half."""
    left = next(vp.decode_gray(synth_video, 0.0, 0.1, 40, 40, 30, crop=(0, 0, 80, 80)))
    right = next(vp.decode_gray(synth_video, 0.0, 0.1, 40, 40, 30, crop=(80, 0, 80, 80)))
    assert (left > 128).sum() > 50
    assert (right > 128).sum() == 0


# -------------------------------------------------------------- store and cache
def spec_for(video, **kw):
    from conftest import synth_spec
    return synth_spec(video, **kw)


def test_build_store_covers_every_frame_with_pts_times(synth_video, cache_dir):
    st = vp.build_store(spec_for(synth_video), cache_dir)
    assert st.count == 90                                          # 3 s * 30 fps, nothing dropped
    assert st.times[0] == 0 and st.times[-1] == pytest.approx(89 / 30)
    assert np.all(np.diff(st.times) > 0)
    assert not st.from_cache
    assert st.bits(0).shape == (64, 128) and st.bits(0).dtype == bool


def test_store_masks_follow_the_moving_square(synth_video, cache_dir):
    st = vp.build_store(spec_for(synth_video), cache_dir)
    st.set_polarity_mode("bright")
    centroids = [np.argwhere(st.mask(i, 40, 10))[:, 1].mean() for i in (0, 20, 40, 60, 80)]
    assert all(b > a for a, b in zip(centroids, centroids[1:]))
    assert st.mask(0, 40, 10).any() and st.mask(0, 40, 10).sum() < 400 * 0.2


def test_one_cache_serves_any_terminal_size(synth_video, cache_dir):
    """Resizing must not need a new decode: masks for every grid come from the same cache file."""
    st = vp.build_store(spec_for(synth_video), cache_dir)
    st.set_polarity_mode("bright")
    sizes = [(20, 5), (40, 10), (80, 20), (128, 64), (200, 50), (300, 75)]
    for cols, rows in sizes:
        m = st.mask(45, cols, rows)
        assert m.shape == (rows, cols)
        assert 0.01 < m.mean() < 0.5
    # the same silhouette at every size: the lit fraction barely changes
    fr = [st.mask(45, c, r).mean() for c, r in sizes]
    assert max(fr) - min(fr) < 0.03
    assert len(list((cache_dir / "processed_frames").glob("*.bits"))) == 1


def test_frame_access_is_clamped_and_reads_one_frame_at_a_time(synth_video, cache_dir):
    st = vp.build_store(spec_for(synth_video), cache_dir)
    assert np.array_equal(st.bits(-5), st.bits(0))
    assert np.array_equal(st.bits(10_000), st.bits(st.count - 1))
    assert st.spec.frame_bytes == 128 * 64 // 8                    # 1 bit per pixel: 1 KB here, 16 KB at 512x256
    assert st.path.stat().st_size == st.count * st.spec.frame_bytes


def test_cache_is_created_and_reused(synth_video, cache_dir):
    s = spec_for(synth_video)
    first = vp.build_store(s, cache_dir)
    second = vp.build_store(s, cache_dir)
    assert second.from_cache
    assert second.count == first.count
    assert all(np.array_equal(first.bits(i), second.bits(i)) for i in (0, 33, 89))
    assert np.allclose(first.coverage, second.coverage, atol=1e-4)


@pytest.mark.parametrize("change", [dict(threshold=60), dict(width=64), dict(start=0.5), dict(end=2.0),
                                    dict(fps=24.0), dict(crop=(0, 0, 80, 40))])
def test_cache_invalidated_by_settings(synth_video, cache_dir, change):
    vp.build_store(spec_for(synth_video), cache_dir)
    assert vp.open_cached(spec_for(synth_video, **change), cache_dir) is None


def test_cache_invalidated_when_source_changes(synth_video, tmp_path, cache_dir):
    src = tmp_path / "copy.mp4"
    shutil.copy(synth_video, src)
    s = spec_for(src)
    vp.build_store(s, cache_dir)
    assert vp.build_store(s, cache_dir).from_cache
    st = src.stat()
    os.utime(src, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))      # modification time changes
    assert not vp.build_store(s, cache_dir).from_cache
    assert vp.build_store(s, cache_dir).from_cache
    with open(src, "ab") as f:                                              # size changes
        f.write(b"\0")
    assert not vp.build_store(s, cache_dir).from_cache


def test_cache_meta_contents(synth_video):
    meta = vp.cache_meta(spec_for(synth_video))
    for key in ("version", "source", "source_size", "source_mtime_ns", "start", "end", "threshold", "fps",
                "crop", "store"):
        assert key in meta
    assert meta["version"] == config.CACHE_FORMAT_VERSION
    json.dumps(meta)
    assert "cols" not in meta and "rows" not in meta                        # terminal size is NOT part of the key


def test_corrupt_or_truncated_cache_is_rebuilt(synth_video, cache_dir):
    s = spec_for(synth_video)
    bits, meta = vp.cache_paths(s, cache_dir)
    vp.build_store(s, cache_dir)
    meta.write_text("{ not json")
    assert vp.open_cached(s, cache_dir) is None
    assert vp.build_store(s, cache_dir).count == 90
    with open(bits, "r+b") as f:                                             # truncated data file
        f.truncate(bits.stat().st_size // 2)
    assert vp.open_cached(s, cache_dir) is None
    assert vp.build_store(s, cache_dir).count == 90
    assert vp.open_cached(s, cache_dir) is not None


def test_incomplete_build_leaves_no_valid_cache(synth_video, cache_dir):
    """Metadata is written last, so an interrupted build can never be mistaken for a finished one."""
    s = spec_for(synth_video)

    def boom(n):
        if n == 10:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        vp.build_store(s, cache_dir, progress=boom)
    assert vp.open_cached(s, cache_dir) is None
    assert not list((cache_dir / "processed_frames").glob("*.partial"))
    assert vp.build_store(s, cache_dir).count == 90


def test_force_rebuild(synth_video, cache_dir):
    s = spec_for(synth_video)
    vp.build_store(s, cache_dir)
    assert not vp.build_store(s, cache_dir, force=True).from_cache


def test_missing_source_is_reported(tmp_path, cache_dir):
    with pytest.raises(vp.MediaError, match="not found"):
        vp.build_store(spec_for(tmp_path / "missing.mp4"), cache_dir)


def test_range_outside_video_yields_clear_error(synth_video, cache_dir):
    with pytest.raises(vp.MediaError, match="No frames"):
        vp.build_store(spec_for(synth_video, start=50.0, end=51.0), cache_dir)


def test_corrupted_video_decode_error(tmp_path, cache_dir):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"\0" * 5000)
    with pytest.raises(vp.MediaError):
        vp.build_store(spec_for(bad), cache_dir)


def test_building_memory_does_not_scale_with_length(synth_video, cache_dir):
    """The builder streams: peak extra memory for a build stays far below the size of the cached frames."""
    import tracemalloc
    tracemalloc.start()
    vp.build_store(spec_for(synth_video), cache_dir)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 2_000_000


# ---------------------------------------------------------------------- polarity
def test_polarity_modes():
    cov = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    assert not vp.polarity_flags(cov, "bright").any()
    assert vp.polarity_flags(cov, "dark").all()


def test_auto_polarity_uses_hysteresis_and_picks_the_minority_colour():
    cov = np.array([0.0, 0.2, 0.5, 0.65, 0.5, 0.45, 0.4, 0.3, 0.5, 0.2])
    flags = vp.polarity_flags(cov, "auto", (0.38, 0.62))
    #            bright-chars ----------v dark-chars (stays until <0.38) ---v bright again
    assert flags.tolist() == [False, False, False, True, True, True, True, False, False, False]


def test_auto_polarity_does_not_flicker_on_noisy_mid_grey():
    rng = np.random.default_rng(0)
    cov = 0.5 + rng.uniform(-0.1, 0.1, 500)
    assert (np.diff(vp.polarity_flags(cov, "auto").astype(int)) != 0).sum() == 0


def test_mask_applies_polarity(synth_video, cache_dir):
    st = vp.build_store(spec_for(synth_video), cache_dir)
    st.set_polarity_mode("bright")
    bright = st.mask(40, 40, 10)
    st.set_polarity_mode("dark")
    assert np.array_equal(st.mask(40, 40, 10), ~bright)


# ----------------------------------------------------------------- responsive grid
SIZES = [(80, 24), (120, 40), (150, 46), (200, 60), (236, 60), (320, 90), (500, 130), (40, 11), (60, 12)]


@pytest.mark.parametrize("w,h", SIZES)
@pytest.mark.parametrize("src", [(640, 320), (1280, 640), (640, 480), (320, 640)])
def test_fit_grid_fits_and_preserves_the_source_shape(w, h, src):
    cols, rows = vp.fit_grid(w, h - 1, *src)
    assert 1 <= cols <= w and 1 <= rows <= h - 1
    true_ratio = src[0] / src[1]
    drawn_ratio = (cols * config.CHAR_ASPECT) / rows            # width/height of the raster in "height units"
    assert drawn_ratio == pytest.approx(true_ratio, rel=0.08) or rows <= 2 or cols <= 2


def test_fit_grid_uses_the_available_space():
    # width-limited: every column is used
    assert vp.fit_grid(150, 60, 640, 320)[0] == 150
    # height-limited: every row is used
    cols, rows = vp.fit_grid(300, 30, 640, 320)
    assert rows == 30 and cols == 120
    # a bigger terminal always gives a bigger (more detailed) raster
    areas = [np.prod(vp.fit_grid(w, h - 1, 640, 320)) for w, h in sorted(SIZES[:6])]
    assert areas == sorted(areas) and len(set(areas)) == len(areas)


def test_fit_grid_respects_the_cell_aspect():
    narrow = vp.fit_grid(300, 60, 640, 320, cell_aspect=0.4)
    wide = vp.fit_grid(300, 60, 640, 320, cell_aspect=0.6)
    assert narrow[0] > wide[0]                                  # skinnier cells => more columns for the same height
    for a, (c, r) in ((0.4, narrow), (0.6, wide)):
        assert (c * a) / r == pytest.approx(2.0, rel=0.05)


def test_fit_grid_never_divides_by_zero_or_goes_negative():
    for args in [(0, 0, 640, 320), (1, 1, 640, 320), (-5, -5, 640, 320), (3, 400, 640, 320), (400, 1, 640, 320)]:
        cols, rows = vp.fit_grid(*args)
        assert cols >= 1 and rows >= 1
    assert vp.fit_grid(10_000, 10_000, 640, 320)[0] == config.MAX_COLS


# ----------------------------------------------------------------- contact sheet
def test_contact_sheet_written(synth_video, tmp_path):
    out = vp.make_contact_sheet(synth_video, tmp_path / "sheet.jpg", 0, 3, 0.5, columns=3, tile_w=160)
    img = cv2.imread(str(out))
    assert img is not None
    assert img.shape[1] == 3 * 160 and img.shape[0] == 2 * 80      # 6 tiles in a 3x2 grid
    assert (img[:20, :95] > 200).mean() > 0.5                      # timestamp label box is drawn
