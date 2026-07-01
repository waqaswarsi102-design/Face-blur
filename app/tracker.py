"""Multi-face CSRT tracker manager for smooth blur between detection frames."""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from app.utils import BBox, bbox_to_tracker_format, tracker_format_to_bbox


class _StaticTracker:
    """Fallback: keep last known bbox when OpenCV trackers are unavailable."""

    def __init__(self, bbox: Tuple[int, int, int, int]) -> None:
        self._bbox = bbox

    def init(self, _frame, bbox: Tuple[int, int, int, int]) -> None:
        self._bbox = bbox

    def update(self, _frame) -> Tuple[bool, Tuple[int, int, int, int]]:
        return True, self._bbox


def _tracker_creators() -> List[Callable]:
    """Return tracker factory callables, best-first."""
    creators: List[Callable] = []

    if hasattr(cv2, "TrackerCSRT") and hasattr(cv2.TrackerCSRT, "create"):
        creators.append(cv2.TrackerCSRT.create)
    if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerCSRT_create"):
        creators.append(cv2.legacy.TrackerCSRT_create)
    if hasattr(cv2, "TrackerKCF") and hasattr(cv2.TrackerKCF, "create"):
        creators.append(cv2.TrackerKCF.create)
    if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerKCF_create"):
        creators.append(cv2.legacy.TrackerKCF_create)
    if hasattr(cv2, "TrackerMIL") and hasattr(cv2.TrackerMIL, "create"):
        creators.append(cv2.TrackerMIL.create)
    if hasattr(cv2, "TrackerMIL_create"):
        creators.append(cv2.TrackerMIL_create)

    return creators


def _create_tracker(bbox: BBox):
    """Create the best available tracker for this environment."""
    x, y, w, h = bbox_to_tracker_format(bbox)
    rect = (x, y, w, h)

    for create in _tracker_creators():
        try:
            tracker = create()
            return tracker
        except (cv2.error, AttributeError):
            continue

    static = _StaticTracker(rect)
    return static


def csrt_available() -> bool:
    """Return True if a real (non-static) tracker can be created."""
    return len(_tracker_creators()) > 0


class TrackedFace:
    """Single tracked face."""

    def __init__(self, tracker_id: int, tracker, bbox: BBox) -> None:
        self.tracker_id = tracker_id
        self.tracker = tracker
        self.bbox = bbox
        self.missed_frames = 0

    def update(self, frame: np.ndarray) -> Optional[BBox]:
        ok, rect = self.tracker.update(frame)
        if not ok:
            self.missed_frames += 1
            return None
        self.bbox = tracker_format_to_bbox(rect)
        self.missed_frames = 0
        return self.bbox


class MultiFaceTracker:
    """Manage multiple trackers for detected faces."""

    MAX_MISSED_FRAMES = 8

    def __init__(self) -> None:
        self._tracks: List[TrackedFace] = []
        self._next_id = 0

    def reset(self) -> None:
        self._tracks.clear()

    def init_from_detections(
        self,
        frame: np.ndarray,
        detections: List[Tuple[int, int, int, int, float]],
    ) -> None:
        """Re-initialize all trackers from fresh detections."""
        self.reset()
        for det in detections:
            bbox = det[:4]
            x, y, w, h = bbox_to_tracker_format(bbox)
            tracker = _create_tracker(bbox)
            try:
                tracker.init(frame, (x, y, w, h))
            except cv2.error:
                continue
            self._tracks.append(TrackedFace(self._next_id, tracker, bbox))
            self._next_id += 1

    def update(self, frame: np.ndarray) -> List[BBox]:
        """Update all trackers and return valid bounding boxes."""
        active: List[TrackedFace] = []
        boxes: List[BBox] = []

        for track in self._tracks:
            bbox = track.update(frame)
            if bbox is not None and track.missed_frames <= self.MAX_MISSED_FRAMES:
                active.append(track)
                boxes.append(bbox)

        self._tracks = active
        return boxes

    def reset_with_frame(
        self,
        frame: np.ndarray,
        bboxes: List[BBox],
    ) -> None:
        """Re-initialize trackers from plain bounding boxes."""
        detections = [(b[0], b[1], b[2], b[3], 1.0) for b in bboxes]
        self.init_from_detections(frame, detections)


MultiTracker = MultiFaceTracker
