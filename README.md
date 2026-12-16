Bad Apple — Terminal Animation
A Python-based terminal animation that recreates the iconic Bad Apple!! music video using ASCII-style rendering and a particle system.
The application processes the original video and renders it directly in the terminal, synchronized with its original audio.
Features
Full-length video playback.
Original audio with synchronized playback.
Dynamic particle-based rendering.
Responsive terminal resizing.
Automatic aspect-ratio correction.
Frame caching for efficient playback.
Pause and resume.
Restart playback.
Clean terminal restoration on exit.
Preview
Requirements
macOS
Python 3
FFmpeg (ffmpeg and ffplay)
A terminal emulator with ANSI escape-sequence support
Installation
Clone the repository:
git clone https://github.com/YOUR_USERNAME/bad-apple-terminal.git
cd bad-apple-terminal

Create a virtual environment:
python3 -m venv .venv
source .venv/bin/activate

Install dependencies:
pip install -r requirements.txt

Install FFmpeg if it is not already installed:
brew install ffmpeg

Video Asset
The original video is not included in this repository.
Place your video file at:
assets/bad_apple.mp4

The application expects this filename and location.
Running
From the project directory:
python main.py

Alternatively:
./run.sh

Maximize the terminal window before starting for a more detailed rendering.
Controls
Key	Action
ENTER	Start playback
SPACE	Pause / Resume
R	Restart
ESC	Exit

Testing
Run the automated test suite:
python -m pytest -v

Project Structure
Bad Apple/
├── assets/
│   └── bad_apple.mp4
├── cache/
├── docs/
├── src/
│   └── bad_apple/
├── tests/
├── main.py
├── run.sh
├── run.command
├── requirements.txt
└── README.md

Technical Notes
Video frames are processed and cached for playback.
Rendering adapts to the current terminal dimensions.
Audio playback is handled separately from video rendering.
The renderer accounts for terminal character-cell proportions.
The application is designed to keep memory usage relatively low during playback.

Built as an experiment in terminal graphics, video processing, and real-time Python rendering.
