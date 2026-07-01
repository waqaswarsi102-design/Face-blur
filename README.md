# Face Blur Studio

Automatically detect and blur faces in video files — including side-profile and partially visible faces. A modern dark-themed desktop app built with Python and CustomTkinter.

## Features

- **Dual face detection**: InsightFace (`buffalo_s`) with YuNet fallback for hard angles
- **Smooth tracking**: OpenCV CSRT trackers between detection passes (`opencv-contrib-python`)
- **Flexible blur**: Ellipse, rectangle, or pixelate — with adjustable intensity and padding
- **Manual zones**: Draw static blur regions on the preview (logos, backgrounds, etc.)
- **Audio preservation**: Remuxes original audio via ffmpeg when available
- **Cross-platform**: Windows, macOS, and Linux

## Requirements

- Python 3.10+
- ffmpeg (optional, for keeping original audio)

## Install

```bash
cd face_blur_studio
pip install -r requirements.txt
```

Or install as a package:

```bash
cd face_blur_studio
pip install .
```

## Run

```bash
python main.py
```

Or after pip install:

```bash
face-blur-studio
```

## First Run Notes

- **InsightFace model**: The `buffalo_s` model (~30 MB) downloads automatically on first use. Internet access is required for the initial download.
- **YuNet model**: The OpenCV YuNet ONNX model downloads automatically to `app/models/` on first use.

## ffmpeg (Audio Preservation)

To keep the original audio track, install ffmpeg and ensure it is on your PATH:

| Platform | Install |
|----------|---------|
| Windows  | `winget install ffmpeg` or `choco install ffmpeg` |
| macOS    | `brew install ffmpeg` |
| Linux    | `sudo apt install ffmpeg` |

Without ffmpeg, the app still produces a blurred video — just without audio.

## GPU Acceleration

For faster inference on NVIDIA GPUs, replace CPU onnxruntime with the GPU build:

```bash
pip uninstall onnxruntime
pip install onnxruntime-gpu
```

InsightFace will automatically use CUDA when available, falling back to CPU silently.

## Usage

1. Click **Open Video** and select an MP4, AVI, MOV, MKV, or WebM file
2. Adjust **Detection Sensitivity** (lower = more faces detected, including difficult angles)
3. Set **Detect Every N Frames** (default 5) — full detection every N frames, CSRT tracking in between
4. Choose blur shape, intensity, and padding
5. Optionally draw **manual blur zones** on the preview (click-drag; right-click to remove)
6. Click **Start Processing**

Output defaults to `yourvideo_blurred.mp4` next to the input file.

## Project Structure

```
face_blur_studio/
├── main.py              # Entry point
├── requirements.txt
├── pyproject.toml
├── README.md
└── app/
    ├── gui.py           # CustomTkinter GUI
    ├── processor.py     # Video processing pipeline
    ├── detector.py      # InsightFace + YuNet detection
    ├── tracker.py       # CSRT multi-face tracker
    └── utils.py         # Blur, IoU, ffmpeg helpers
```

## License

MIT
