from pathlib import Path

import pytest

from bad_apple import config
from bad_apple import video_processor as vp


def test_no_playback_restriction_in_config():
    """The default is the whole video: no start/end timestamps are baked into the configuration."""
    assert config.TRIM_START == 0.0
    assert config.TRIM_END is None
    assert config.SEGMENT_LOOP is False
    assert not hasattr(config, "SEGMENT_START") and not hasattr(config, "SEGMENT_END")
    assert not hasattr(config, "SEGMENT_MODE")


def test_expected_settings_exist():
    for name in ("SOURCE_VIDEO", "TRIM_START", "TRIM_END", "SEGMENT_LOOP", "AUDIO_FILE", "MAX_COLS", "MIN_COLS",
                 "MIN_ROWS", "CHAR_ASPECT", "FPS", "THRESHOLD", "POLARITY", "CHAR_PALETTE", "CACHE_WIDTH",
                 "TRANSFORM_DURATION", "PARTICLE_DENSITY", "CYAN_RGB", "WHITE_RGB", "CACHE_DIR", "AUDIO_VOLUME"):
        assert hasattr(config, name), name
    assert not hasattr(config, "TERMINAL_COLS"), "the raster width must follow the terminal, not a constant"
    assert isinstance(config.SOURCE_VIDEO, Path)
    assert config.SOURCE_VIDEO.name == "bad_apple.mp4"
    assert config.FPS in (24, 30)
    assert 0 <= config.THRESHOLD <= 255
    assert config.POLARITY in ("auto", "bright", "dark")
    assert config.CACHE_WIDTH % 8 == 0


@pytest.mark.parametrize("start,end", [(5, 5), (6, 5), (-1, 3)])
def test_invalid_ranges_rejected(start, end):
    with pytest.raises(ValueError):
        vp.validate_segment(start, end)


def test_range_must_lie_inside_media():
    with pytest.raises(ValueError):
        vp.validate_segment(10, 12, media_duration=5)
    with pytest.raises(ValueError):
        vp.validate_segment(1, 99, media_duration=5)
    vp.validate_segment(1, 2, media_duration=5)


@pytest.mark.skipif(not config.SOURCE_VIDEO.exists(), reason="real video not present")
def test_default_range_is_the_whole_real_video():
    info = vp.probe(config.SOURCE_VIDEO)
    assert vp.resolve_range(info) == (0.0, info.duration)
