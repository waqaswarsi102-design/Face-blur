"""Face detection using InsightFace (buffalo_s) with YuNet fallback."""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from app.utils import Detection, merge_detections

YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_MODEL_NAME = "face_detection_yunet_2023mar.onnx"
IOU_MERGE_THRESHOLD = 0.3


def _model_cache_dir() -> Path:
    cache = Path(__file__).resolve().parent / "models"
    cache.mkdir(parents=True, exist_ok=True)
    return cache


def _ensure_yunet_model() -> Path:
    model_path = _model_cache_dir() / YUNET_MODEL_NAME
    if not model_path.exists():
        urllib.request.urlretrieve(YUNET_MODEL_URL, model_path)
    return model_path


class FaceDetector:
    """Dual-model face detector: InsightFace primary, YuNet fallback."""

    def __init__(self, confidence_threshold: float = 0.4) -> None:
        self.confidence_threshold = confidence_threshold
        self._insightface = None
        self._yunet: Optional[cv2.FaceDetectorYN] = None
        self._yunet_input_size: Optional[tuple[int, int]] = None

    def _init_insightface(self) -> None:
        if self._insightface is not None:
            return
        from insightface.app import FaceAnalysis

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        try:
            self._insightface = FaceAnalysis(
                name="buffalo_s",
                providers=providers,
            )
            self._insightface.prepare(ctx_id=0, det_size=(640, 640))
        except Exception:
            self._insightface = FaceAnalysis(
                name="buffalo_s",
                providers=["CPUExecutionProvider"],
            )
            self._insightface.prepare(ctx_id=-1, det_size=(640, 640))

    def _init_yunet(self, frame_shape: tuple[int, int]) -> None:
        if self._yunet is not None and self._yunet_input_size == frame_shape:
            return
        model_path = str(_ensure_yunet_model())
        h, w = frame_shape
        self._yunet = cv2.FaceDetectorYN.create(
            model_path,
            "",
            (w, h),
            score_threshold=max(0.1, self.confidence_threshold - 0.1),
            nms_threshold=0.3,
            top_k=5000,
        )
        self._yunet_input_size = (h, w)

    def _detect_insightface(self, frame: np.ndarray) -> List[Detection]:
        self._init_insightface()
        assert self._insightface is not None

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = self._insightface.get(rgb)
        detections: List[Detection] = []

        for face in faces:
            score = float(face.det_score)
            if score < self.confidence_threshold:
                continue
            x1, y1, x2, y2 = face.bbox.astype(int)
            detections.append((x1, y1, x2, y2, score))

        return detections

    def _detect_yunet(self, frame: np.ndarray) -> List[Detection]:
        h, w = frame.shape[:2]
        self._init_yunet((h, w))
        assert self._yunet is not None

        self._yunet.setInputSize((w, h))
        _, faces = self._yunet.detect(frame)
        detections: List[Detection] = []

        if faces is None:
            return detections

        for face in faces:
            x, y, fw, fh = face[:4]
            score = float(face[14]) if len(face) > 14 else float(face[-1])
            if score < self.confidence_threshold:
                continue
            x1, y1 = int(x), int(y)
            x2, y2 = int(x + fw), int(y + fh)
            detections.append((x1, y1, x2, y2, score))

        return detections

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Run both detectors and merge results."""
        insight_dets = self._detect_insightface(frame)
        yunet_dets = self._detect_yunet(frame)
        combined = insight_dets + yunet_dets
        return merge_detections(combined, IOU_MERGE_THRESHOLD)

    def set_confidence(self, threshold: float) -> None:
        """Update confidence threshold (0.1–0.9)."""
        self.confidence_threshold = max(0.1, min(0.9, threshold))
