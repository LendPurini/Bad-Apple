# Bad Apple!! — self-rewriting terminal

The whole of *Bad Apple!!*, rebuilt out of its own source code, entirely inside the terminal. Launch it
and a dense wall of cyan/white code fills the screen. Press **ENTER**: the characters tear loose, fly
across the terminal and re-assemble into the video — from its first frame to its last, with the
original soundtrack — and the picture always fills as much of your terminal as its shape allows,
re-fitting itself live if you resize or go fullscreen.

## Run

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt     # numpy, opencv-python-headless, rich
python main.py                                # or ./run.sh, or double-click run.command
```

Needs macOS Terminal/iTerm2 and `ffmpeg`, `ffprobe`, `ffplay` on `PATH` (`brew install ffmpeg`). The
source video must be at `/Users/hehe/Desktop/Bad Apple/assets/bad_apple.mp4` (it is only ever read).
The first launch decodes the video once (~5 s, progress bar) and cuts the audio (~2 s); later launches
start instantly. **Maximise the window or go fullscreen for the most detail.**

| Key | Action |
|---|---|
| ENTER | start the transformation (and replay from the end screen) |
| SPACE | pause / resume (picture and sound) |
| R | restart from 0:00 (picture and sound) |
| ESC / Q | stop and exit |

Flags: `--no-audio`, `--volume N`, `--polarity auto|bright|dark`, `--rebuild` (ignore the frame cache),
`--info`, `--debug` (slow-frame log in `cache/run.log`), and opt-in trimming `--start S` / `--end S`
(the default is always the whole video).

## Full-length playback

Nothing about the video's length is written in the code. `ffprobe` supplies it, and `main.py` plays
`[0, duration]`:

| | measured from `assets/bad_apple.mp4` |
|---|---|
| Container duration | 219.126712 s |
| Video | AV1 1280×640, 30 fps constant (packet PTS step 0.033333 s), **6572 frames**, PTS 0.0 → 219.0333 s |
| Audio | AAC stereo 44.1 kHz, 219.126712 s (≈60 ms longer than the video) |

All 6572 frames are decoded onto the PTS timeline (ffmpeg's `fps` filter, so variable-frame-rate
sources work too). The 1280×640 frame is a composite; the clean silhouette is the **top-right
640×320 quadrant** (`config.SOURCE_CROP`), a 2:1 picture. At the end the last frame is held, the
letters flow back into code, and a completion screen offers replay.

The earlier version played only a hardcoded 215.40–217.10 s clip; that restriction (`SEGMENT_START/END`,
a seek offset on the audio, a pre-sized frame array) is gone entirely — a test greps the source to keep it gone.

## Responsive rendering

The raster is recomputed from the **live** terminal size, every frame of the loop:

```
rows = cols × (src_h / src_w) × cell_aspect          cell_aspect = cell width / cell height (≈ 0.5)
cols = min(terminal columns, available rows ÷ (…), MAX_COLS)
```

* **Aspect ratio & cells.** Glyph cells are about twice as tall as wide, so a 2:1 picture needs ≈ 4
  columns per row (`fit_grid` in `video_processor.py`). If the terminal reports its pixel size
  (iTerm2 does) the real cell aspect is used; Terminal.app reports none, so `config.CHAR_ASPECT = 0.5`
  applies. The picture is centred, never stretched, never clipped, and uses all the width *or* height
  available — whichever runs out first.
* **More space = more detail, not bigger glyphs.** 80×24 → 80×20 cells; 150×46 → 150×38;
  236×62 → 236×59 (≈14 000 particles). The raster is a different resolution, sampled from the same source.
* **Resizing mid-playback.** A change in terminal size triggers `App._handle_resize`: re-fit the grid,
  rebuild the code art and particle field *from their sources* (seeded generator + the cached current
  frame, so nothing accumulates error however often you resize), and redraw the **current** frame.
  The timeline, the frame index and the audio process are not touched: no restart, no seek, no drift.
  Shrink below 40×11 and a "terminal too small" message appears and the show pauses until there is room.
* The opening code art, the transformation and the end screen all use the live size too.

## Frame cache (bounded memory)

```
ffmpeg ─crop─▶ 512×256 gray ─threshold─▶ 1 bit/pixel ─▶ cache/processed_frames/frames_<key>.bits   (16 KB/frame, 108 MB total)
                                                          + frames_<key>.json (metadata, per-frame coverage)
playback:  pread ONE frame → unpack → area-resize to the current cols×rows → threshold
```

* Decoding happens once; the cache is **independent of terminal size**, so resizing never re-decodes
  (a resize costs ~0.3 ms of area-resampling). Peak RSS while playing: ≈ 55–70 MB, flat for the whole video.
* The key covers: source path, size and mtime, playback range, fps, crop, threshold, store resolution
  and a format version. Any change rebuilds; the metadata file is written *last*, so an interrupted build
  (or a truncated/corrupt file) is never trusted.
* Contact sheets and other derived data live in `cache/`; `assets/bad_apple.mp4` is never modified.

## Particles, polarity and the opening

Every glyph of the start-screen code is a persistent particle. Per frame, particles on still-lit cells
stay put, particles whose cell went dark are freed, new cells are paired with freed particles *locally*
(8×4 blocks, then Z-order rank), and the rest fade in from a hidden reserve or out — about 0.5 ms of
matching, smoothstep-eased moves with a slight arc. Bad Apple alternates white-on-black and black-on-white
scenes, so with `POLARITY = "auto"` the *minority* colour (with hysteresis) is the one drawn in characters:
the figure is always what's made of code. `bright` / `dark` force one.

The video opens with ~1.5 s of black, which is the transformation's natural stage: the code scatters
and dissolves, then glyphs fly in from all over the screen as the first figure appears.

## Synchronization

One master `Timeline` (monotonic clock, pauses excluded). The frame shown is the one whose PTS ≤
elapsed + `PARTICLE_LEAD` (0.12 s, so travelling glyphs arrive on time). The audio is cut from the MP4's
own track into a WAV and played by ffplay. ffplay prints its audio clock (`M-A:`); from it the app
derives the wall-clock instant at which audio time 0 became **audible** — about 0.25–0.29 s after spawn
on this machine — and anchors the video timeline there (the previous "first output" signal was ~160 ms
too early). Measured over 40 s, ffplay's clock tracks the monotonic clock to ≈ 1 ms/min, so over the
219 s video drift stays in the single-digit milliseconds; no correction loop is used.

**Pause** kills ffplay; **resume** respawns it with `-ss <position>` and re-anchors the video clock to
the restarted audio. (`SIGSTOP`/`SIGCONT` was tested and rejected: the audio device keeps running while
the process is stopped and ~1.2 s of a 1.5 s pause was skipped.) **Restart** stops both and begins again at 0.
Audio and picture start together when the transformation ends (~2 s after ENTER).

## Performance (measured)

Whole video, real frames, 236×62 terminal (raster 236×59, ~14 000 particles), simulated at full speed:
mean 2.6 ms/frame, p99 4.3 ms, max 17 ms (budget 33 ms); output mean 8 KB/frame, worst 85 KB at a polarity
flip; 55 MB of terminal output in total. Real-time run in a 150×46 pty: ≈ 10–15 % of one core, RSS 40–66 MB.

## Code map

```
main.py              preflight, frame-cache build (progress bar), audio extraction, launch
config.py            every tunable (no timestamps of the video live here)
video_processor.py   ffprobe, FrameStore cache, fit_grid, polarity, contact sheets
audio.py             audio cut + ffplay manager (clock parsing, pause/resume by respawn)
animation.py         Timeline + App state machine (IDLE → TRANSFORM → PREROLL → PLAYING → ENDING → DONE)
particle_system.py   particles, local matching, easing
codegen.py           the fake source-code composition      renderer.py   differential ANSI renderer
terminal_manager.py  alt screen, cursor, cbreak, cell aspect, guaranteed restoration
input_handler.py     non-blocking keys                      utils.py      easing, Z-order, 256-colour LUT
```

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests -q          # ~50 s
```

Synthetic media (a tone WAV and a 3 s 160×80 clip with a sweeping square, made by ffmpeg into
`cache/test_media/`) drive almost everything; **mocked**: the audio player (`FakeAudio`) and the clock in
the App tests. **Real**: ffplay process tests (`volume 0`), `main.py` in a pseudo-terminal, and — skipped
when the MP4 is absent — checks against the actual video (6572 frames present, late frames have content, audio
non-silent at 5 s / 110 s / 200 s and spanning the full length).
Coverage: full-video range and frame order, cache creation/invalidation/corruption/interruption, grid fitting
at 80×24 … 500×130, resize sequences (120×40 → 200×60 → 80×24 → 160×50) with timeline/audio untouched,
particle validity after dozens of resizes, pause/resume/restart/exit, process cleanup, terminal restoration.

## Known limitations

* Not verified by me: actual **Terminal.app fullscreen / green-button maximise** (I drove a pseudo-terminal at
  80×24 … 236×62 with real resize signals; Terminal.app delivers the same size change) and what the sound
  *sounds* like. Sync numbers above are measurements, not a listening test; Bluetooth headphones add their own
  delay — nudge with `config.AUDIO_LATENCY_TRIM`.
* Scene cuts and polarity flips re-assign most particles at once; a 1–2 frame "burst" is inherent.
* Colours are xterm-256 (Terminal.app has no truecolor); only the cyan→white ramp is used.
* Raster width is capped at `MAX_COLS = 480`; the cache resolution (512 px wide) limits useful detail beyond ~250 columns.
* A very wide terminal leaves side margins: the picture keeps its 2:1 shape instead of stretching.
