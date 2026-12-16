"""Synthetic media fixtures.  Tests never need the real Bad Apple video."""
from __future__ import annotations

import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

MEDIA = ROOT / "cache" / "test_media"
SR = 44100


def make_tone_wav(path: Path, seconds: float = 2.0, freqs=(440.0, 660.0)) -> Path:
    t = np.arange(int(SR * seconds)) / SR
    x = sum(np.sin(2 * np.pi * f * t) for f in freqs) / len(freqs) * 0.3
    data = (x * 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data.tobytes())
    return path


def make_video(path: Path, with_audio: bool = True, seconds: int = 3) -> Path:
    """160x80 @30fps: a white 30x30 square sweeping left->right (x = 40*t px) on black."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y",
           "-f", "lavfi", "-i", f"color=black:s=160x80:r=30:d={seconds}",
           "-f", "lavfi", "-i", f"color=white:s=30x30:r=30:d={seconds}"]
    if with_audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=44100:duration={seconds}"]
    cmd += ["-filter_complex", "[0][1]overlay=x='t*40':y=25,format=yuv420p[v]", "-map", "[v]"]
    if with_audio:
        cmd += ["-map", "2:a", "-c:a", "aac", "-ac", "2"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, check=True)
    return path


@pytest.fixture(scope="session")
def tone_wav() -> Path:
    return make_tone_wav(MEDIA / "tone.wav")


@pytest.fixture(scope="session")
def synth_video() -> Path:
    return make_video(MEDIA / "synthetic.mp4", with_audio=True)


@pytest.fixture(scope="session")
def synth_silent_video() -> Path:
    return make_video(MEDIA / "synthetic_silent.mp4", with_audio=False)


def synth_spec(video: Path, **kw):
    """Whole-video spec for the 3 s, 160x80 synthetic clip (cache resolution 128x64)."""
    from bad_apple import video_processor as vp
    base = dict(source=video, start=0.0, end=3.0, threshold=128, fps=30.0, crop=None, width=128,
                src_w=160, src_h=80)
    base.update(kw)
    return vp.SegmentSpec(**base)


@pytest.fixture
def store(synth_video, cache_dir):
    from bad_apple import video_processor as vp
    st = vp.build_store(synth_spec(synth_video), cache_dir)
    st.set_polarity_mode("bright")
    yield st
    st.close()


@pytest.fixture
def cache_dir(tmp_path) -> Path:
    return tmp_path / "cache"


class FakeClock:
    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()
