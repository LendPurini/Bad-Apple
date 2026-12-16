#!/usr/bin/env python
"""Bad Apple!! - the whole video, rewritten out of source code, inside the terminal."""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

MISSING = []
for _mod, _pkg in (("numpy", "numpy"), ("cv2", "opencv-python-headless"), ("rich", "rich")):
    try:
        __import__(_mod)
    except ImportError:
        MISSING.append(_pkg)
if MISSING:
    sys.exit(f"Missing Python packages: {', '.join(MISSING)}\n"
             f"Install them in the project venv:  python -m pip install -r requirements.txt")

from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn, TimeRemainingColumn

import config
from animation import App
from audio import AudioError, AudioPlayer, extract_segment_audio
from input_handler import InputHandler
from terminal_manager import TerminalManager, TerminationRequested
from video_processor import MediaError, SegmentSpec, build_store, make_contact_sheet, open_cached, probe, resolve_range

console = Console()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", type=Path, default=config.SOURCE_VIDEO, help="source MP4 (read-only)")
    p.add_argument("--start", type=float, help="optional trim: start time (s); default 0 (whole video)")
    p.add_argument("--end", type=float, help="optional trim: end time (s); default the end of the video")
    p.add_argument("--polarity", choices=("auto", "bright", "dark"), default=config.POLARITY,
                   help="which pixels become characters (default: the minority colour per scene)")
    p.add_argument("--threshold", type=int, default=config.THRESHOLD)
    p.add_argument("--crop", metavar="X,Y,W,H|none", help="source crop in pixels (default: config.SOURCE_CROP)")
    p.add_argument("--volume", type=int, default=config.AUDIO_VOLUME, help="ffplay volume 0-100")
    p.add_argument("--no-audio", action="store_true", help="play silently")
    p.add_argument("--rebuild", action="store_true", help="ignore the frame cache")
    p.add_argument("--info", action="store_true", help="print media info and the playback range, then exit")
    p.add_argument("--contact-sheet", nargs=3, type=float, metavar=("START", "END", "STEP"),
                   help="write a timestamped contact sheet to cache/ and exit")
    p.add_argument("--contact-sheet-out", type=Path, default=config.CONTACT_SHEET, help="where --contact-sheet writes")
    p.add_argument("--debug", action="store_true", help="log to cache/run.log")
    return p.parse_args(argv)


def parse_crop(text: str | None):
    if text is None:
        return config.SOURCE_CROP
    if text.lower() == "none":
        return None
    try:
        x, y, w, h = (int(v) for v in text.split(","))
        assert w > 0 and h > 0 and x >= 0 and y >= 0
        return x, y, w, h
    except (ValueError, AssertionError):
        fail(f"Invalid --crop {text!r}: expected X,Y,W,H in pixels or 'none'", 2)


def fail(msg: str, code: int = 1):
    console.print(Panel(msg, title="Bad Apple", border_style="red"))
    sys.exit(code)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.debug:
        config.CACHE_DIR.mkdir(exist_ok=True)
        logging.basicConfig(filename=config.CACHE_DIR / "run.log", level=logging.DEBUG,
                            format="%(asctime)s %(levelname)s %(message)s")

    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            fail(f"[bold]{tool}[/] not found on PATH.\nInstall FFmpeg:  brew install ffmpeg")
    if not args.video.exists():
        fail(f"Video not found:\n  [bold]{args.video}[/]\n\nExpected the supplied MP4 at\n"
             f"  {config.SOURCE_VIDEO}")
    try:
        info = probe(args.video)
        start, end = resolve_range(info, args.start, args.end)     # default: the WHOLE video, from ffprobe
    except (MediaError, ValueError) as e:
        fail(str(e))
    crop = parse_crop(args.crop)

    if args.contact_sheet:
        s, e, step = args.contact_sheet
        out = make_contact_sheet(args.video, args.contact_sheet_out, s, e, step, crop=crop if args.crop else None)
        console.print(f"contact sheet written to {out}")
        return 0

    if args.info:
        console.print(info)
        console.print(f"playback range: {start:.3f}s -> {end:.3f}s ({end - start:.3f}s), crop={crop}")
        return 0

    if not sys.stdin.isatty() or not sys.stdout.isatty():
        fail("This must be run in an interactive terminal (Terminal.app / iTerm2).")
    tw, th = shutil.get_terminal_size()
    if tw < config.MIN_COLS or th < config.MIN_ROWS + 1:
        fail(f"Terminal too small ({tw}x{th}). Enlarge it to at least {config.MIN_COLS}x{config.MIN_ROWS + 1} "
             f"(maximise or go fullscreen for the best picture) and run again.")

    spec = SegmentSpec(args.video, start, end, args.threshold, config.FPS, crop,
                       config.CACHE_WIDTH, info.width, info.height)
    try:
        segment = open_cached(spec, config.CACHE_DIR) if not args.rebuild else None
        if segment is None:
            expected = max(1, int((end - start) * config.FPS))
            with Progress(TextColumn("[bold]Preparing frames (first run only)"), BarColumn(),
                          TaskProgressColumn(), TimeRemainingColumn(), console=console) as bar:
                task = bar.add_task("", total=expected)
                segment = build_store(spec, config.CACHE_DIR, force=args.rebuild,
                                      progress=lambda n: bar.update(task, completed=n))
        segment.set_polarity_mode(args.polarity)
    except (MediaError, ValueError) as e:
        fail(str(e))

    audio, note = None, ""
    if args.no_audio or not config.AUDIO_ENABLED:
        note = "audio off"
    elif not shutil.which("ffplay"):
        note = "no audio: ffplay not found (brew install ffmpeg)"
    else:
        src = args.video
        if not info.has_audio:
            if config.AUDIO_FILE and Path(config.AUDIO_FILE).exists():
                src = Path(config.AUDIO_FILE)
            else:
                console.print("[yellow]The video has no audio stream. Set config.AUDIO_FILE to a separate "
                              "soundtrack to hear it; playing silently.[/]")
                note = "no audio stream in video"
                src = None
        if src is not None:
            try:
                with console.status("Extracting audio (first run only)..."):
                    wav = extract_segment_audio(src, start, end,
                                                config.CACHE_DIR / "audio" / f"audio_{start:.3f}-{end:.3f}.wav")
                audio = AudioPlayer(wav, args.volume)
            except (AudioError, OSError) as e:
                note = f"no audio: {e}"
                console.print(f"[yellow]{note}[/]")

    term = TerminalManager()
    stats = None
    try:
        with term:
            app = App(segment, term.size, lambda b: (sys.stdout.buffer.write(b), sys.stdout.buffer.flush()),
                      InputHandler(term.fd).poll, audio, note,
                      cell_aspect_fn=lambda: term.cell_aspect(config.CHAR_ASPECT))
            try:
                app.run()
            finally:
                stats = app.stats
                if audio:
                    audio.stop()
    except TerminationRequested as e:
        console.print(f"terminated ({e})")
    except KeyboardInterrupt:
        pass
    finally:
        if audio:
            audio.stop()
        segment.close()
    if stats:
        lat = stats["audio_latency"]
        console.print(f"[dim]{stats['frames']} frames, {stats['late']} late, slowest {stats['max_ms']:.1f} ms, "
                      f"{stats['resizes']} resizes, audio audible {lat * 1000:.0f} ms after spawn[/]"
                      if lat else
                      f"[dim]{stats['frames']} frames, {stats['late']} late, slowest {stats['max_ms']:.1f} ms, "
                      f"{stats['resizes']} resizes[/]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
