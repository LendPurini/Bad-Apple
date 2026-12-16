"""Probing, contact sheets, and the disk-backed, resolution-independent frame cache.

Architecture (bounded memory, no per-terminal-size cache):

  ffmpeg --crop--> 512x256 gray --threshold--> 1 bit/pixel  ==>  cache/processed_frames/frames_<key>.bits
                                                                (16 KB per frame, ~108 MB for the whole video)
  at playback:  pread one frame (16 KB) -> unpack -> area-resize to the CURRENT cols x rows -> threshold

So the whole decode happens once per (source, range, crop, threshold); resizing the terminal only
re-runs a ~0.3 ms area resize of the frame being shown.  RAM use is independent of video length.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from bad_apple import config


class MediaError(RuntimeError):
    pass


# ----------------------------------------------------------------------- probing
@dataclass
class MediaInfo:
    duration: float                 # container duration (what the whole video lasts)
    width: int
    height: int
    fps: float
    video_codec: str
    audio_codec: str | None
    audio_sample_rate: int | None
    audio_channels: int | None
    video_duration: float | None = None
    audio_duration: float | None = None
    video_frames: int | None = None

    @property
    def has_audio(self) -> bool:
        return self.audio_codec is not None


def _fraction(s: str) -> float:
    try:
        n, d = s.split("/")
        return float(n) / float(d) if float(d) else 0.0
    except ValueError:
        return float(s or 0)


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def probe(path: Path) -> MediaInfo:
    path = Path(path)
    if not path.exists():
        raise MediaError(f"Video not found: {path}")
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
            capture_output=True, text=True, check=True)
    except FileNotFoundError as e:
        raise MediaError("ffprobe is not installed (brew install ffmpeg)") from e
    except subprocess.CalledProcessError as e:
        raise MediaError(f"ffprobe could not read {path}: {e.stderr.strip()}") from e
    data = json.loads(r.stdout)
    v = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    if v is None:
        raise MediaError(f"{path} has no video stream")
    fps = _fraction(v.get("avg_frame_rate", "0/0")) or _fraction(v.get("r_frame_rate", "0/0")) or 30.0
    duration = _num(data["format"].get("duration")) or _num(v.get("duration")) or 0.0
    if duration <= 0:
        raise MediaError(f"{path}: could not determine the duration")
    nb = v.get("nb_frames")
    return MediaInfo(
        duration=duration, width=int(v["width"]), height=int(v["height"]), fps=fps,
        video_codec=v["codec_name"],
        audio_codec=a["codec_name"] if a else None,
        audio_sample_rate=int(a["sample_rate"]) if a else None,
        audio_channels=int(a["channels"]) if a else None,
        video_duration=_num(v.get("duration")), audio_duration=_num(a.get("duration")) if a else None,
        video_frames=int(nb) if nb and str(nb).isdigit() else None)


# ------------------------------------------------------------- playback range
def validate_segment(start: float, end: float, media_duration: float | None = None) -> None:
    """Check a playback range (the whole video, or an opt-in trim)."""
    if not (start >= 0 and end > start):
        raise ValueError(f"Invalid segment: start={start}, end={end} (need 0 <= start < end)")
    if media_duration is not None and start >= media_duration:
        raise ValueError(f"Segment start {start}s is beyond the video duration {media_duration:.2f}s")
    if media_duration is not None and end > media_duration + 0.5:
        raise ValueError(f"Segment end {end}s is beyond the video duration {media_duration:.2f}s")


def resolve_range(info: MediaInfo, start: float | None = None, end: float | None = None) -> tuple[float, float]:
    """Playback range: defaults to the WHOLE video, `[0, info.duration]` straight from ffprobe."""
    s = config.TRIM_START if start is None else start
    e = (config.TRIM_END if config.TRIM_END is not None else info.duration) if end is None else end
    e = min(e, info.duration)
    validate_segment(s, e, info.duration)
    return float(s), float(e)


# --------------------------------------------------------------- responsive grid
def fit_grid(avail_cols: int, avail_rows: int, src_w: int, src_h: int,
             cell_aspect: float = config.CHAR_ASPECT, max_cols: int | None = None) -> tuple[int, int]:
    """Largest (cols, rows) raster that fits `avail_cols x avail_rows` cells with the source's true shape.

    A cell is `cell_aspect` (= width/height, ~0.5) as wide as it is tall, so a raster of cols x rows
    cells covers cols*cell_aspect : rows in "height units".  Requiring that to equal src_w : src_h gives
    rows = cols * (src_h/src_w) * cell_aspect.  Whichever of width/height runs out first limits the size.
    """
    max_cols = max_cols or config.MAX_COLS
    avail_cols, avail_rows = max(1, int(avail_cols)), max(1, int(avail_rows))
    cell_aspect = min(max(cell_aspect, 0.2), 1.5)
    ratio = (src_h / src_w) * cell_aspect               # rows per column
    cols = min(avail_cols, max_cols, max(1, int(avail_rows / ratio)))
    rows = max(1, min(avail_rows, round(cols * ratio)))
    return max(1, cols), rows


# -------------------------------------------------------------------- frame decode
def _crop_filter(crop) -> str:
    return f"crop={crop[2]}:{crop[3]}:{crop[0]}:{crop[1]}," if crop else ""


def decode_gray(source: Path, start: float, duration: float, width: int, height: int,
                fps: float, crop=None):
    """Yield grayscale uint8 frames (height, width) sampled at `fps` on the PTS timeline."""
    vf = f"{_crop_filter(crop)}fps={fps},scale={width}:{height}:flags=area,format=gray"
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.4f}", "-i", str(source), "-t", f"{duration:.4f}",
           "-an", "-vf", vf, "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError as e:
        raise MediaError("ffmpeg is not installed (brew install ffmpeg)") from e
    size = width * height
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(height, width)
    finally:
        proc.stdout.close()
        if proc.poll() is None:
            proc.kill()
        err = proc.stderr.read().decode(errors="replace").strip()
        proc.stderr.close()
        proc.wait()
        if proc.returncode not in (0, -9) and err:
            raise MediaError(f"ffmpeg failed decoding {source}: {err}")


def to_mask(gray: np.ndarray, cols: int, rows: int, threshold: int) -> np.ndarray:
    """Resize a grayscale frame to the character grid and threshold it (True = bright)."""
    if gray.shape != (rows, cols):
        gray = cv2.resize(gray, (cols, rows), interpolation=cv2.INTER_AREA)
    return gray >= threshold


# -------------------------------------------------------------------------- spec
@dataclass(frozen=True)
class SegmentSpec:
    """What gets cached: source, playback range, crop, threshold, frame rate."""
    source: Path
    start: float
    end: float
    threshold: int = config.THRESHOLD
    fps: float = config.FPS
    crop: tuple[int, int, int, int] | None = None
    width: int = config.CACHE_WIDTH
    src_w: int = 0
    src_h: int = 0

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def aspect(self) -> tuple[int, int]:
        """(w, h) of the picture the cache holds (the crop if any, else the source frame)."""
        if self.crop:
            return self.crop[2], self.crop[3]
        return self.src_w or 2, self.src_h or 1

    @property
    def store_size(self) -> tuple[int, int]:
        w = max(8, (self.width // 8) * 8)                     # rows must be a whole number of bytes
        aw, ah = self.aspect
        return w, max(1, round(w * ah / aw))

    @property
    def frame_bytes(self) -> int:
        w, h = self.store_size
        return w * h // 8


def cache_meta(spec: SegmentSpec) -> dict:
    st = Path(spec.source).stat()
    return {
        "version": config.CACHE_FORMAT_VERSION,
        "source": str(Path(spec.source).resolve()),
        "source_size": st.st_size,
        "source_mtime_ns": st.st_mtime_ns,
        "start": round(spec.start, 6), "end": round(spec.end, 6),
        "threshold": spec.threshold, "fps": spec.fps,
        "crop": list(spec.crop) if spec.crop else None,
        "store": list(spec.store_size),
    }


def cache_paths(spec: SegmentSpec, cache_dir: Path) -> tuple[Path, Path]:
    key = hashlib.sha1(json.dumps(
        {k: cache_meta(spec)[k] for k in ("source", "start", "end", "threshold", "fps", "crop", "store")},
        sort_keys=True).encode()).hexdigest()[:12]
    base = Path(cache_dir) / "processed_frames" / f"frames_{key}"
    return base.with_suffix(".bits"), base.with_suffix(".json")


# ----------------------------------------------------------------- polarity
def polarity_flags(coverage: np.ndarray, mode: str = config.POLARITY,
                   hysteresis: tuple[float, float] = config.POLARITY_HYSTERESIS) -> np.ndarray:
    """Per-frame flag: True => the DARK pixels are the characters (mask is inverted).

    "auto" picks the minority colour so the figure itself is what is built from code, with hysteresis so
    mid-grey scenes do not flicker between the two.
    """
    n = len(coverage)
    if mode == "bright":
        return np.zeros(n, bool)
    if mode == "dark":
        return np.ones(n, bool)
    lo, hi = hysteresis
    out = np.zeros(n, bool)
    state = False
    for i, c in enumerate(coverage):
        if not state and c > hi:
            state = True
        elif state and c < lo:
            state = False
        out[i] = state
    return out


# --------------------------------------------------------------------- store
class FrameStore:
    """Read-only, disk-backed view of the cached frames.  Holds one frame in memory at a time."""

    def __init__(self, spec: SegmentSpec, bits_path: Path, count: int, coverage: np.ndarray,
                 from_cache: bool = False):
        self.spec = spec
        self.path = Path(bits_path)
        self.count = int(count)
        self.coverage = coverage.astype(np.float32)
        self.times = np.arange(self.count, dtype=np.float64) / spec.fps
        self.from_cache = from_cache
        self._w, self._h = spec.store_size
        self._fb = spec.frame_bytes
        self._fd: int | None = None
        self.polarity = polarity_flags(self.coverage)

    @property
    def duration(self) -> float:
        return self.spec.duration

    def set_polarity_mode(self, mode: str) -> None:
        self.polarity = polarity_flags(self.coverage, mode)

    def _read(self, i: int) -> bytes:
        if self._fd is None:
            self._fd = os.open(self.path, os.O_RDONLY)
        return os.pread(self._fd, self._fb, i * self._fb)

    def bits(self, i: int) -> np.ndarray:
        """Frame i at cache resolution as a (h, w) bool array (True = bright)."""
        i = min(max(int(i), 0), self.count - 1)
        raw = np.frombuffer(self._read(i), np.uint8)
        return np.unpackbits(raw).reshape(self._h, self._w).astype(bool)

    def mask(self, i: int, cols: int, rows: int) -> np.ndarray:
        """Cells to fill for frame i on a cols x rows grid (polarity applied).  Any grid size works."""
        b = self.bits(i)
        if (self._h, self._w) != (rows, cols):
            g = cv2.resize(b.view(np.uint8) * 255, (cols, rows), interpolation=cv2.INTER_AREA)
            m = g >= 128
        else:
            m = b
        return ~m if self.polarity[min(max(int(i), 0), self.count - 1)] else m

    def close(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def open_cached(spec: SegmentSpec, cache_dir: Path) -> FrameStore | None:
    """Return the store only if its metadata matches `spec` exactly and the data file is complete."""
    bits, meta_path = cache_paths(spec, cache_dir)
    if not bits.exists() or not meta_path.exists():
        return None
    try:
        doc = json.loads(meta_path.read_text())
        if doc["meta"] != cache_meta(spec):
            return None
        n = int(doc["count"])
        cov = np.asarray(doc["coverage"], dtype=np.float32)
        if n <= 0 or len(cov) != n or bits.stat().st_size != n * spec.frame_bytes:
            return None
    except Exception:           # truncated / corrupt / stale cache is simply rebuilt
        return None
    return FrameStore(spec, bits, n, cov, from_cache=True)


def build_store(spec: SegmentSpec, cache_dir: Path = config.CACHE_DIR, force: bool = False,
                progress=None) -> FrameStore:
    """Decode the range once, streaming 1-bit frames to disk (constant memory), then cache."""
    validate_segment(spec.start, spec.end)
    if not Path(spec.source).exists():
        raise MediaError(f"Video not found: {spec.source}")
    if not force:
        hit = open_cached(spec, cache_dir)
        if hit is not None:
            return hit
    bits_path, meta_path = cache_paths(spec, cache_dir)
    bits_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.unlink(missing_ok=True)                    # metadata is written LAST: its presence = complete
    part = bits_path.with_suffix(".partial")
    w, h = spec.store_size
    coverage: list[float] = []
    n = 0
    try:
        with open(part, "wb") as f:
            for g in decode_gray(spec.source, spec.start, spec.duration, w, h, spec.fps, spec.crop):
                b = g >= spec.threshold
                coverage.append(float(b.mean()))
                f.write(np.packbits(b).tobytes())
                n += 1
                if progress:
                    progress(n)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    if n == 0:
        part.unlink(missing_ok=True)
        raise MediaError(f"No frames decoded from {spec.source} in {spec.start}-{spec.end}s "
                         "(corrupted file, or range outside the video)")
    part.replace(bits_path)
    doc = {"meta": cache_meta(spec), "count": n, "coverage": [round(c, 5) for c in coverage]}
    tmp = meta_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc))
    tmp.replace(meta_path)
    return FrameStore(spec, bits_path, n, np.asarray(coverage, np.float32), from_cache=False)


# -------------------------------------------------------------------- contact sheet
def make_contact_sheet(source: Path, out: Path, start: float, end: float, step: float,
                       columns: int = 7, tile_w: int = 256, crop=None) -> Path:
    """Timestamped contact sheet (this ffmpeg build lacks drawtext, so labels use OpenCV)."""
    tile_h = tile_w // 2 if crop is None else round(tile_w * crop[3] / crop[2])
    vf_crop = _crop_filter(crop)
    tiles = []
    for t in np.arange(start, end, step):
        r = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(source), "-frames:v", "1",
             "-vf", f"{vf_crop}scale={tile_w}:{tile_h}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
            capture_output=True)
        raw = np.frombuffer(r.stdout, np.uint8)
        tile = raw.reshape(tile_h, tile_w, 3).copy() if raw.size == tile_w * tile_h * 3 \
            else np.zeros((tile_h, tile_w, 3), np.uint8)
        cv2.rectangle(tile, (0, 0), (95, 20), (255, 255, 255), -1)
        cv2.putText(tile, f"{t:7.2f}s", (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        tiles.append(tile)
    if not tiles:
        raise MediaError("empty contact sheet range")
    while len(tiles) % columns:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return out
