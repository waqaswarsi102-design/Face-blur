"""Helper utilities: IoU, blur effects, bbox drawing, ffmpeg checks."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np

BBox = Tuple[int, int, int, int]  # x1, y1, x2, y2
Detection = Tuple[int, int, int, int, float]  # x1, y1, x2, y2, confidence


def calculate_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Intersection-over-union for two boxes [x1, y1, x2, y2]."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


def merge_detections(
    detections: List[Detection],
    iou_threshold: float = 0.3,
) -> List[Detection]:
    """Merge overlapping detections, keeping the higher-confidence box."""
    if not detections:
        return []

    sorted_dets = sorted(detections, key=lambda d: d[4], reverse=True)
    merged: List[Detection] = []

    for det in sorted_dets:
        box = det[:4]
        if any(calculate_iou(box, kept[:4]) >= iou_threshold for kept in merged):
            continue
        merged.append(det)

    return merged


def expand_bbox(
    bbox: BBox,
    padding: int,
    frame_width: int,
    frame_height: int,
) -> BBox:
    """Expand a bounding box by padding, clamped to frame bounds."""
    x1, y1, x2, y2 = bbox
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(frame_width, x2 + padding)
    y2 = min(frame_height, y2 + padding)
    return x1, y1, x2, y2


def _ensure_odd_kernel(value: int) -> int:
    kernel = max(5, min(51, value))
    if kernel % 2 == 0:
        kernel += 1 if kernel < 51 else -1
    return kernel


def apply_blur_region(
    frame: np.ndarray,
    bbox: BBox,
    blur_intensity: int,
    blur_shape: str,
    padding: int = 0,
) -> None:
    """Apply blur inside bbox (in-place). blur_shape: ellipse | rectangle | pixelate."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = expand_bbox(bbox, padding, w, h)
    if x2 <= x1 or y2 <= y1:
        return

    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return

    kernel = _ensure_odd_kernel(blur_intensity)

    if blur_shape == "pixelate":
        block = max(4, kernel // 2)
        small_w = max(1, (x2 - x1) // block)
        small_h = max(1, (y2 - y1) // block)
        small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
        blurred = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    else:
        blurred = cv2.GaussianBlur(roi, (kernel, kernel), 0)

    if blur_shape == "ellipse":
        mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        center = ((x2 - x1) // 2, (y2 - y1) // 2)
        axes = (max(1, (x2 - x1) // 2), max(1, (y2 - y1) // 2))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
        mask_3 = cv2.merge([mask, mask, mask])
        roi[:] = np.where(mask_3 > 0, blurred, roi)
    else:
        roi[:] = blurred


def draw_bbox(
    frame: np.ndarray,
    bbox: BBox,
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
    label: str | None = None,
) -> None:
    """Draw a bounding box (and optional label) on frame."""
    x1, y1, x2, y2 = bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    if label:
        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )


def bbox_to_tracker_format(bbox: BBox) -> Tuple[int, int, int, int]:
    """Convert [x1,y1,x2,y2] to OpenCV tracker format (x,y,w,h)."""
    x1, y1, x2, y2 = bbox
    return x1, y1, max(1, x2 - x1), max(1, y2 - y1)


def tracker_format_to_bbox(rect: Sequence[float]) -> BBox:
    """Convert OpenCV tracker (x,y,w,h) to [x1,y1,x2,y2]."""
    x, y, w, h = rect
    return int(x), int(y), int(x + w), int(y + h)


def default_output_path(input_path: str | Path) -> Path:
    """Generate default output path: input_blurred.mp4."""
    path = Path(input_path)
    return path.with_name(f"{path.stem}_blurred{path.suffix}")


def default_full_blur_output_path(input_path: str | Path) -> Path:
    """Generate default output path for full-video blur."""
    path = Path(input_path)
    return path.with_name(f"{path.stem}_fullblur{path.suffix}")


def blur_intensity_to_sigma(blur_intensity: int) -> float:
    """Map the 5–51 intensity slider to a Gaussian sigma.

    Kept consistent between the live preview, the ffmpeg fast path, and the
    OpenCV fallback so the result always matches what the user previews.
    """
    intensity = max(5, min(51, int(blur_intensity)))
    return round(intensity / 3.0, 2)


def blur_full_frame(frame: np.ndarray, blur_intensity: int) -> np.ndarray:
    """Blur the entire frame (optimized for video).

    Heavy blur uses downscale → blur → upscale for speed on HD footage.
    BORDER_REFLECT keeps edges clean (no white/black corner bleed).
    """
    sigma = blur_intensity_to_sigma(blur_intensity)
    work = frame if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    h, w = work.shape[:2]
    max_dim = max(h, w)

    # Fast path: blur at reduced resolution, then upscale (much faster on HD/4K).
    blur_target = 480
    if max_dim > blur_target:
        scale = blur_target / max_dim
        sw = max(1, int(w * scale))
        sh = max(1, int(h * scale))
        small = cv2.resize(work, (sw, sh), interpolation=cv2.INTER_AREA)
        small_sigma = max(0.8, sigma * scale)
        small_blur = cv2.GaussianBlur(
            small, (0, 0), small_sigma, borderType=cv2.BORDER_REFLECT
        )
        return cv2.resize(small_blur, (w, h), interpolation=cv2.INTER_LINEAR)

    return cv2.GaussianBlur(work, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def ffmpeg_available() -> bool:
    """Return True if ffmpeg is on PATH."""
    return shutil.which("ffmpeg") is not None


def remux_audio(
    video_no_audio: str | Path,
    original_video: str | Path,
    output_path: str | Path,
) -> bool:
    """Copy audio from original video into processed video using ffmpeg."""
    video_no_audio = str(video_no_audio)
    original_video = str(original_video)
    output_path = str(output_path)

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        video_no_audio,
        "-i",
        original_video,
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        output_path,
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
        return result.returncode == 0
    except OSError:
        return False
