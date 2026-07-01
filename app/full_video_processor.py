"""Full-frame video blur processing."""

from __future__ import annotations

import os
import queue
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import cv2

from app.processor import load_first_frame
from app.utils import (
    blur_full_frame,
    blur_intensity_to_sigma,
    default_full_blur_output_path,
    ffmpeg_available,
    remux_audio,
)

# UI updates are throttled — live preview resize is costly on long videos.
PROGRESS_INTERVAL = 4
PREVIEW_INTERVAL = 12


@dataclass
class FullVideoBlurSettings:
    input_path: str
    output_path: str = ""
    blur_intensity: int = 25
    keep_audio: bool = True

    def resolved_output_path(self) -> Path:
        if self.output_path:
            return Path(self.output_path)
        return default_full_blur_output_path(self.input_path)


class FullVideoBlurProcessor:
    """Apply blur to every frame of a video."""

    def __init__(
        self,
        settings: FullVideoBlurSettings,
        progress_queue: queue.Queue,
        cancel_event,
    ) -> None:
        self.settings = settings
        self.progress_queue = progress_queue
        self.cancel_event = cancel_event

    def _emit(self, event_type: str, **kwargs) -> None:
        self.progress_queue.put({"type": event_type, "mode": "full_blur", **kwargs})

    def process(self) -> None:
        # Prefer ffmpeg's native blur — multithreaded and far faster than a
        # Python/OpenCV per-frame loop. Fall back to OpenCV if it's unavailable
        # or fails (e.g. missing libx264).
        if ffmpeg_available():
            self._emit("status", message="Blurring with ffmpeg (fast)...")
            if self._process_ffmpeg():
                return
            self._emit(
                "warning",
                message="ffmpeg blur failed — falling back to slower CPU mode.",
            )
        self._process_opencv()

    def _video_meta(self, path: str) -> tuple[float, int, int, int]:
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        cap.release()
        return fps, width, height, total

    def _process_ffmpeg(self) -> bool:
        """Blur the whole video in one ffmpeg pass. Returns True on success."""
        input_path = self.settings.input_path
        output_path = self.settings.resolved_output_path()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        _, _, _, total_frames = self._video_meta(input_path)
        sigma = blur_intensity_to_sigma(self.settings.blur_intensity)

        audio_args = ["-c:a", "copy"] if self.settings.keep_audio else ["-an"]
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            input_path,
            "-vf",
            f"gblur=sigma={sigma}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            *audio_args,
            "-progress",
            "pipe:1",
            "-nostats",
            str(output_path),
        ]

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        except OSError:
            return False

        start_time = time.perf_counter()
        preview_frame = load_first_frame(input_path)
        if preview_frame is not None:
            self._emit(
                "progress",
                progress=0.0,
                frame=0,
                total=total_frames,
                fps=0.0,
                eta_sec=0.0,
                preview=self._downscale_preview(
                    blur_full_frame(preview_frame, self.settings.blur_intensity)
                ),
                message="Blurring with ffmpeg (fast)...",
            )

        assert proc.stdout is not None
        for line in proc.stdout:
            if self.cancel_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                if output_path.exists():
                    try:
                        output_path.unlink()
                    except OSError:
                        pass
                self._emit("cancelled")
                return True

            line = line.strip()
            if line.startswith("frame="):
                try:
                    frame_n = int(line.split("=", 1)[1])
                except ValueError:
                    continue
                elapsed = time.perf_counter() - start_time
                proc_fps = frame_n / elapsed if elapsed > 0 else 0.0
                if total_frames > 0:
                    progress = min(1.0, frame_n / total_frames)
                    eta_sec = (total_frames - frame_n) / proc_fps if proc_fps > 0 else 0
                else:
                    progress = 0.0
                    eta_sec = 0.0
                self._emit(
                    "progress",
                    progress=progress,
                    frame=frame_n,
                    total=total_frames,
                    fps=proc_fps,
                    eta_sec=eta_sec,
                    preview=None,
                    message=f"Blurring frame {frame_n} of {total_frames}...",
                )

        return_code = proc.wait()
        if return_code != 0:
            if output_path.exists() and output_path.stat().st_size == 0:
                try:
                    output_path.unlink()
                except OSError:
                    pass
            # Signal caller to fall back to the OpenCV path.
            return False

        self._emit(
            "done",
            output_path=str(output_path),
            message=f"Done! Saved to: {output_path}",
        )
        return True

    def _process_opencv(self) -> None:
        input_path = self.settings.input_path
        output_path = self.settings.resolved_output_path()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            self._emit("error", message=f"Cannot open video: {input_path}")
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        if width <= 0 or height <= 0:
            cap.release()
            self._emit("error", message="Invalid video dimensions.")
            return

        temp_video: str | None = None
        write_path = str(output_path)
        remux_needed = self.settings.keep_audio and ffmpeg_available()

        if self.settings.keep_audio and not ffmpeg_available():
            self._emit(
                "warning",
                message="ffmpeg not found on PATH — output will have no audio.",
            )

        if remux_needed:
            fd, temp_video = tempfile.mkstemp(suffix=".mp4")
            os.close(fd)
            write_path = temp_video

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(write_path, fourcc, fps, (width, height))
        if not writer.isOpened():
            cap.release()
            if temp_video and os.path.exists(temp_video):
                os.remove(temp_video)
            self._emit("error", message="Cannot create output video writer.")
            return

        frame_idx = 0
        start_time = time.perf_counter()
        success = False
        blur_intensity = self.settings.blur_intensity

        try:
            while True:
                if self.cancel_event.is_set():
                    self._emit("cancelled")
                    break

                ret, frame = cap.read()
                if not ret:
                    success = True
                    break

                blurred = blur_full_frame(frame, blur_intensity)
                writer.write(blurred)
                frame_idx += 1

                if frame_idx % PROGRESS_INTERVAL != 0 and frame_idx != total_frames:
                    continue

                elapsed = time.perf_counter() - start_time
                proc_fps = frame_idx / elapsed if elapsed > 0 else 0.0

                if total_frames > 0:
                    progress = frame_idx / total_frames
                    eta_sec = (total_frames - frame_idx) / proc_fps if proc_fps > 0 else 0
                else:
                    progress = 0.0
                    eta_sec = 0.0

                preview = None
                if frame_idx % PREVIEW_INTERVAL == 0 or frame_idx == total_frames:
                    preview = self._downscale_preview(blurred)

                self._emit(
                    "progress",
                    progress=progress,
                    frame=frame_idx,
                    total=total_frames,
                    fps=proc_fps,
                    eta_sec=eta_sec,
                    preview=preview,
                    message=f"Blurring frame {frame_idx} of {total_frames}...",
                )

            writer.release()
            writer = None
            cap.release()
            cap = None

            if self.cancel_event.is_set():
                if os.path.exists(write_path):
                    os.remove(write_path)
                return

            if not success and frame_idx == 0:
                self._emit("error", message="Video contains no readable frames.")
                if temp_video and os.path.exists(temp_video):
                    os.remove(temp_video)
                return

            if remux_needed and temp_video:
                self._emit("status", message="Remuxing audio...")
                if remux_audio(temp_video, input_path, str(output_path)):
                    os.remove(temp_video)
                    temp_video = None
                else:
                    self._emit(
                        "warning",
                        message="Audio remux failed — saving video without audio.",
                    )
                    import shutil

                    shutil.move(temp_video, str(output_path))
                    temp_video = None
            elif temp_video:
                import shutil

                shutil.move(temp_video, str(output_path))
                temp_video = None

            self._emit(
                "done",
                output_path=str(output_path),
                message=f"Done! Saved to: {output_path}",
            )

        except Exception as exc:
            self._emit("error", message=str(exc))
            if temp_video and os.path.exists(temp_video):
                try:
                    os.remove(temp_video)
                except OSError:
                    pass
        finally:
            if cap is not None and cap.isOpened():
                cap.release()
            if writer is not None and writer.isOpened():
                writer.release()

    @staticmethod
    def _downscale_preview(frame, max_width: int = 640):
        h, w = frame.shape[:2]
        if w <= max_width:
            return frame
        scale = max_width / w
        new_h = max(1, int(h * scale))
        return cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)
