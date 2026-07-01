"""Target-size video compression using ffmpeg two-pass encoding."""

from __future__ import annotations

import os
import queue
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import cv2

from app.utils import ffmpeg_available

# Leave headroom so the result stays *under* the requested size.
SIZE_SAFETY_FACTOR = 0.92
# Audio bitrate reserved from the budget (kbps).
AUDIO_BITRATE_KBPS = 128
MIN_VIDEO_BITRATE_KBPS = 100


def default_compressed_output_path(input_path: str | Path) -> Path:
    path = Path(input_path)
    return path.with_name(f"{path.stem}_compressed{path.suffix}")


def get_video_duration(path: str) -> float:
    """Return video duration in seconds (best effort)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return 0.0
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    cap.release()
    if fps > 0 and frames > 0:
        return frames / fps
    return 0.0


@dataclass
class CompressSettings:
    input_path: str
    output_path: str = ""
    target_mb: float = 100.0
    keep_audio: bool = True

    def resolved_output_path(self) -> Path:
        if self.output_path:
            return Path(self.output_path)
        return default_compressed_output_path(self.input_path)


class VideoCompressor:
    """Compress a video to a target file size with ffmpeg two-pass x264."""

    def __init__(
        self,
        settings: CompressSettings,
        progress_queue: queue.Queue,
        cancel_event,
    ) -> None:
        self.settings = settings
        self.progress_queue = progress_queue
        self.cancel_event = cancel_event

    def _emit(self, event_type: str, **kwargs) -> None:
        self.progress_queue.put({"type": event_type, "mode": "compress", **kwargs})

    def _meta(self) -> tuple[float, int, float]:
        cap = cv2.VideoCapture(self.settings.input_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        cap.release()
        duration = total_frames / fps if fps > 0 and total_frames > 0 else 0.0
        return fps, total_frames, duration

    def _compute_video_bitrate_kbps(self, duration: float) -> int:
        target_bits = self.settings.target_mb * 8 * 1000 * 1000 * SIZE_SAFETY_FACTOR
        audio_bits = (
            AUDIO_BITRATE_KBPS * 1000 * duration if self.settings.keep_audio else 0
        )
        usable_bits = max(0.0, target_bits - audio_bits)
        video_kbps = (usable_bits / duration) / 1000 if duration > 0 else 0
        return int(max(MIN_VIDEO_BITRATE_KBPS, video_kbps))

    def process(self) -> None:
        if not ffmpeg_available():
            self._emit(
                "error",
                message="ffmpeg is required for compression but was not found on PATH.",
            )
            return

        input_path = self.settings.input_path
        output_path = self.settings.resolved_output_path()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        fps, total_frames, duration = self._meta()
        if duration <= 0:
            self._emit("error", message="Could not determine video duration.")
            return

        video_kbps = self._compute_video_bitrate_kbps(duration)

        log_dir = tempfile.mkdtemp(prefix="fbs_compress_")
        passlog = os.path.join(log_dir, "ff2pass")

        try:
            ok = self._run_pass(
                pass_no=1,
                video_kbps=video_kbps,
                passlog=passlog,
                output_path=output_path,
                total_frames=total_frames,
            )
            if not ok:
                return

            ok = self._run_pass(
                pass_no=2,
                video_kbps=video_kbps,
                passlog=passlog,
                output_path=output_path,
                total_frames=total_frames,
            )
            if not ok:
                return

            actual_mb = output_path.stat().st_size / (1000 * 1000) if output_path.exists() else 0
            self._emit(
                "done",
                output_path=str(output_path),
                message=(
                    f"Done! {actual_mb:.1f} MB (target {self.settings.target_mb:.0f} MB) "
                    f"— saved to: {output_path}"
                ),
            )
        finally:
            for suffix in ("", "-0.log", "-0.log.mbtree", ".log", ".log.mbtree"):
                p = passlog + suffix
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass
            try:
                os.rmdir(log_dir)
            except OSError:
                pass

    def _run_pass(
        self,
        pass_no: int,
        video_kbps: int,
        passlog: str,
        output_path: Path,
        total_frames: int,
    ) -> bool:
        input_path = self.settings.input_path

        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            input_path,
            "-c:v",
            "libx264",
            "-b:v",
            f"{video_kbps}k",
            "-pass",
            str(pass_no),
            "-passlogfile",
            passlog,
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
        ]

        if pass_no == 1:
            cmd += ["-an", "-f", "mp4", os.devnull]
        else:
            if self.settings.keep_audio:
                cmd += ["-c:a", "aac", "-b:a", f"{AUDIO_BITRATE_KBPS}k"]
            else:
                cmd += ["-an"]
            cmd += [str(output_path)]

        cmd += ["-progress", "pipe:1", "-nostats"]

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            self._emit("error", message=f"Failed to launch ffmpeg: {exc}")
            return False

        start_time = time.perf_counter()
        # Pass 1 occupies 0–50% of the bar, pass 2 occupies 50–100%.
        base = 0.0 if pass_no == 1 else 0.5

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
                return False

            line = line.strip()
            if not line.startswith("frame="):
                continue
            try:
                frame_n = int(line.split("=", 1)[1])
            except ValueError:
                continue

            elapsed = time.perf_counter() - start_time
            proc_fps = frame_n / elapsed if elapsed > 0 else 0.0
            if total_frames > 0:
                frac = min(1.0, frame_n / total_frames)
                eta_this = (total_frames - frame_n) / proc_fps if proc_fps > 0 else 0
                eta_sec = eta_this + (total_frames / proc_fps if pass_no == 1 and proc_fps > 0 else 0)
            else:
                frac = 0.0
                eta_sec = 0.0

            self._emit(
                "progress",
                progress=base + frac * 0.5,
                frame=frame_n,
                total=total_frames,
                fps=proc_fps,
                eta_sec=eta_sec,
                preview=None,
                message=f"Pass {pass_no}/2 — frame {frame_n} of {total_frames}...",
            )

        return_code = proc.wait()
        if return_code != 0:
            err = proc.stderr.read() if proc.stderr else ""
            self._emit(
                "error",
                message=f"ffmpeg pass {pass_no} failed: {err.strip()[:200] or 'unknown error'}",
            )
            return False

        return True
