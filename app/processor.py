"""Core video processing pipeline with threading support."""

from __future__ import annotations

import os
import queue
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from app.detector import FaceDetector
from app.tracker import MultiFaceTracker
from app.utils import (
    BBox,
    apply_blur_region,
    default_output_path,
    ffmpeg_available,
    remux_audio,
)


@dataclass
class ProcessingSettings:
    input_path: str
    output_path: str = ""
    confidence: float = 0.4
    detect_every_n: int = 5
    blur_intensity: int = 25
    blur_shape: str = "ellipse"
    padding: int = 10
    keep_audio: bool = True
    manual_zones: List[BBox] = field(default_factory=list)

    def resolved_output_path(self) -> Path:
        if self.output_path:
            return Path(self.output_path)
        return default_output_path(self.input_path)


class VideoProcessor:
    """Process video frames: detect, track, blur faces and manual zones."""

    def __init__(
        self,
        settings: ProcessingSettings,
        progress_queue: queue.Queue,
        cancel_event: threading.Event,
    ) -> None:
        self.settings = settings
        self.progress_queue = progress_queue
        self.cancel_event = cancel_event
        self.detector: Optional[FaceDetector] = None
        self.tracker = MultiFaceTracker()
        self._model_loaded = False

    def _emit(self, event_type: str, **kwargs) -> None:
        self.progress_queue.put({"type": event_type, **kwargs})

    def _ensure_detector(self) -> FaceDetector:
        if self.detector is None:
            self._emit("status", message="Loading model...")
            try:
                self.detector = FaceDetector(
                    confidence_threshold=self.settings.confidence,
                )
                self._model_loaded = True
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load face detection model: {exc}. "
                    "Ensure you have internet access on first run."
                ) from exc
        return self.detector

    def _run_detection(self, frame: np.ndarray) -> List[BBox]:
        detector = self._ensure_detector()
        detector.set_confidence(self.settings.confidence)
        detections = detector.detect(frame)
        self.tracker.init_from_detections(frame, detections)
        return [d[:4] for d in detections]

    def _blur_all_regions(
        self,
        frame: np.ndarray,
        face_boxes: List[BBox],
    ) -> np.ndarray:
        s = self.settings
        for bbox in face_boxes:
            apply_blur_region(frame, bbox, s.blur_intensity, s.blur_shape, s.padding)
        for zone in s.manual_zones:
            apply_blur_region(frame, zone, s.blur_intensity, s.blur_shape, 0)
        return frame

    def process(self) -> None:
        """Run the full video processing pipeline (call from worker thread)."""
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

        temp_video: Optional[str] = None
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
        detect_every = max(1, self.settings.detect_every_n)
        start_time = time.perf_counter()
        last_face_count = 0
        success = False

        try:
            while True:
                if self.cancel_event.is_set():
                    self._emit("cancelled")
                    break

                ret, frame = cap.read()
                if not ret:
                    success = True
                    break

                run_detect = (
                    frame_idx % detect_every == 0
                    or len(self.tracker._tracks) == 0
                )

                if run_detect:
                    face_boxes = self._run_detection(frame)
                    last_face_count = len(face_boxes)
                else:
                    face_boxes = self.tracker.update(frame)
                    last_face_count = len(face_boxes)

                self._blur_all_regions(frame, face_boxes)
                writer.write(frame)

                frame_idx += 1
                elapsed = time.perf_counter() - start_time
                proc_fps = frame_idx / elapsed if elapsed > 0 else 0.0

                if total_frames > 0:
                    progress = frame_idx / total_frames
                    remaining_frames = total_frames - frame_idx
                    eta_sec = remaining_frames / proc_fps if proc_fps > 0 else 0
                else:
                    progress = 0.0
                    eta_sec = 0.0

                preview = self._downscale_preview(frame)
                self._emit(
                    "progress",
                    progress=progress,
                    frame=frame_idx,
                    total=total_frames,
                    fps=proc_fps,
                    eta_sec=eta_sec,
                    face_count=last_face_count,
                    preview=preview,
                    message=f"Processing frame {frame_idx} of {total_frames}...",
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
    def _downscale_preview(frame: np.ndarray, max_width: int = 640) -> np.ndarray:
        h, w = frame.shape[:2]
        if w <= max_width:
            return frame.copy()
        scale = max_width / w
        new_h = max(1, int(h * scale))
        return cv2.resize(frame, (max_width, new_h))


def process_video(
    input_path: str,
    output_path: str,
    settings: ProcessingSettings,
    progress_queue: queue.Queue,
    cancel_event: threading.Event,
) -> None:
    """Entry point for background video processing."""
    settings.input_path = input_path
    settings.output_path = output_path
    processor = VideoProcessor(settings, progress_queue, cancel_event)
    processor.process()


def load_first_frame(video_path: str) -> Optional[np.ndarray]:
    """Load the first frame of a video file."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None


def get_video_info(video_path: str) -> Tuple[int, int, float, int]:
    """Return (width, height, fps, frame_count)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0, 0, 0.0, 0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return width, height, fps, count
