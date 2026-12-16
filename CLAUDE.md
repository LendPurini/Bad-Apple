# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A terminal-only animation: a screen of fake source code whose characters physically re-assemble into the
**entire** `assets/bad_apple.mp4` (0 s → end, length from ffprobe), synced to its original audio, fitted live to
the terminal size. No GUI/browser. Python 3.13, macOS; deps in `requirements.txt` (numpy, opencv-python-headless,
rich) plus `ffmpeg`/`ffprobe`/`ffplay` binaries. See README.md for measurements.

## Commands

```bash
source .venv/bin/activate                 # always use the existing .venv; never create another
python main.py                            # run (needs a real tty); ./run.sh also works
python main.py --info                     # media info + playback range, no tty needed
python main.py --contact-sheet 0 219 4    # timestamped contact sheet -> cache/contact_sheet.jpg
python -m pytest tests -q                 # whole suite (~50 s; synthetic media, ffplay at volume 0)
python -m pytest tests/test_responsive.py -q -k resize     # a subset
python main.py --debug                    # logs slow frames to cache/run.log
```

## Architecture (read several files to see it)

- **No video timestamps in code.** Playback range = `[0, ffprobe duration]` (`resolve_range`); `--start/--end` are
  opt-in trims. A test greps the sources for the old 215.4/217.1 restriction and for `SEGMENT_*`/`INVERT`.
- `video_processor.py` — `FrameStore`: ffmpeg pipe → crop 640×320 quadrant → 512×256 → **1 bit/pixel**, streamed to
  `cache/processed_frames/frames_<key>.bits` (+`.json` written last = completeness marker). Playback `pread`s one
  16 KB frame and area-resizes to the *current* grid, so the cache is terminal-size independent and memory is flat.
  `fit_grid` (cell-aspect-corrected) and `polarity_flags` (auto = minority colour with hysteresis) live here too.
  OpenCV can't decode this AV1; `drawtext` is missing from this ffmpeg build (contact-sheet labels use OpenCV).
- `animation.py` — `Timeline` (master clock; may start in the future/past to line up with audio; `resume(at=)`)
  and `App`, a state machine IDLE → TRANSFORM → PREROLL → PLAYING → ENDING → DONE driven by `step()`; `run()` only
  paces it. `step()` polls the terminal size every frame; `_handle_resize` re-fits the grid and rebuilds the code
  art + particles from sources, snapping to the current frame **without touching timeline/audio**. Everything
  (clock, size, output, input, audio, cell aspect) is injected, so tests drive it with a fake clock.
- `particle_system.py` — struct-of-arrays particles persisting across frames; `assign_mask` keeps particles on
  still-lit cells and pairs freed ones with newly lit cells locally. Never reassign globally per frame.
- `audio.py` — whole-range audio is cut to `cache/audio/audio_<start>-<end>.wav`; ffplay runs at `-loglevel info`
  and its `M-A:` clock gives the *audible* origin (~0.27 s after spawn). **Never pause with SIGSTOP** (audio is
  skipped); pause kills ffplay, resume respawns with `-ss`. Stop uses SIGKILL (SIGTERM stalls the loop ~250 ms).
  ffplay exits 0 on errors, so failure = "exited without ever reporting a clock".
- `renderer.py` — differential ANSI writes, xterm-256 colours, explicit black background (Terminal.app has no
  truecolor). `terminal_manager.py` restores the terminal on every exit path and reports cell aspect when the
  terminal gives pixel sizes.

## Gotchas

- `cache/` is derived data (gitignored except contact sheets); `assets/bad_apple.mp4` is read-only.
- Tests must not need the real video (real-video tests skip if absent) and must run ffplay with `volume=0`.
- The video starts with ~1.5 s of black; the opening transformation relies on that (particles dissolve, then fly in).
- Audio and picture start together when the transformation ends, not at ENTER (deliberate, for sync).
