"""Main CustomTkinter GUI for Face Blur Studio."""

from __future__ import annotations

import os
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import List, Optional, Tuple

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image, ImageTk

from app.compressor import (
    CompressSettings,
    VideoCompressor,
    default_compressed_output_path,
    get_video_duration,
)
from app.detector import FaceDetector
from app.full_video_processor import FullVideoBlurProcessor, FullVideoBlurSettings
from app.processor import ProcessingSettings, VideoProcessor, get_video_info, load_first_frame
from app.utils import (
    BBox,
    blur_full_frame,
    default_full_blur_output_path,
    default_output_path,
    draw_bbox,
    ffmpeg_available,
)

BODY_FONT = ("Segoe UI", 12)
HEADER_FONT = ("Segoe UI", 14, "bold")
VIDEO_TYPES = [
    ("Video files", "*.mp4 *.avi *.mov *.mkv *.webm"),
    ("All files", "*.*"),
]


class FaceBlurApp(ctk.CTk):
    """Face Blur Studio main application window."""

    def __init__(self) -> None:
        super().__init__()

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("📷 Face Blur Studio")
        self.geometry("1280x800")
        self.minsize(1280, 800)

        self.input_path: Optional[str] = None
        self.output_path: Optional[str] = None
        self.original_frame: Optional[np.ndarray] = None
        self.frame_width = 0
        self.frame_height = 0
        self.total_frames = 0

        self.manual_zones: List[BBox] = []
        self.detected_faces: List[BBox] = []

        self._detector: Optional[FaceDetector] = None
        self._detect_thread: Optional[threading.Thread] = None

        self._draw_start: Optional[Tuple[int, int]] = None
        self._draw_rect_id: Optional[int] = None
        self._display_scale = 1.0
        self._display_offset = (0, 0)
        self._photo_image: Optional[ImageTk.PhotoImage] = None

        self._fv_display_scale = 1.0
        self._fv_display_offset = (0, 0)
        self._fv_photo_image: Optional[ImageTk.PhotoImage] = None

        self._processing = False
        self._processing_mode = "face"
        self._progress_queue: queue.Queue = queue.Queue()
        self._cancel_event = threading.Event()
        self._worker: Optional[threading.Thread] = None

        self._build_ui()
        self._poll_queue()

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.tabview = ctk.CTkTabview(self, command=self._on_tab_changed)
        self.tabview.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        self.tabview.add("Face Blur")
        self.tabview.add("Full Video Blur")
        self.tabview.add("Compress Video")

        self.face_tab = self.tabview.tab("Face Blur")
        self.full_tab = self.tabview.tab("Full Video Blur")
        self.compress_tab = self.tabview.tab("Compress Video")

        for tab in (self.face_tab, self.full_tab, self.compress_tab):
            tab.grid_columnconfigure(1, weight=1)
            tab.grid_rowconfigure(0, weight=1)

        self._build_face_tab()
        self._build_full_video_tab()
        self._build_compress_tab()

    def _section_header(self, parent, row: int, text: str) -> None:
        label = ctk.CTkLabel(
            parent,
            text=text,
            font=HEADER_FONT,
            text_color=("#d0d0d0", "#c8c8c8"),
            anchor="w",
        )
        label.grid(row=row, column=0, sticky="ew", pady=(12, 4), padx=4)

    # ── Face Blur tab ──────────────────────────────────────────────

    def _build_face_tab(self) -> None:
        self.left_panel = ctk.CTkScrollableFrame(self.face_tab, width=320, corner_radius=0)
        self.left_panel.grid(row=0, column=0, rowspan=2, sticky="nsew", padx=(0, 4))
        self.left_panel.grid_columnconfigure(0, weight=1)

        self.right_panel = ctk.CTkFrame(self.face_tab, fg_color="transparent")
        self.right_panel.grid(row=0, column=1, sticky="nsew", padx=8, pady=8)
        self.right_panel.grid_rowconfigure(0, weight=1)
        self.right_panel.grid_columnconfigure(0, weight=1)

        self.progress_panel = ctk.CTkFrame(self.face_tab, fg_color="transparent")
        self.progress_panel.grid(row=1, column=1, sticky="ew", padx=8, pady=(0, 8))
        self.progress_panel.grid_columnconfigure(0, weight=1)

        self._build_video_input_section(self.left_panel, self._open_video)
        self._build_detection_section()
        self._build_manual_section()
        self._build_face_output_section()
        self._build_face_preview()
        self._build_progress_section(self.progress_panel)

    def _build_video_input_section(self, parent, open_command, prefix: str = "") -> None:
        row = 0
        self._section_header(parent, row, "VIDEO INPUT")
        row += 1

        btn = ctk.CTkButton(
            parent,
            text="Open Video",
            corner_radius=8,
            command=open_command,
        )
        btn.grid(row=row, column=0, sticky="ew", padx=8, pady=4)
        setattr(self, f"{prefix}open_btn", btn)
        row += 1

        filename_label = ctk.CTkLabel(
            parent,
            text="No video selected",
            font=BODY_FONT,
            wraplength=280,
            anchor="w",
        )
        filename_label.grid(row=row, column=0, sticky="ew", padx=8, pady=2)
        setattr(self, f"{prefix}filename_label", filename_label)
        row += 1

        thumb = ctk.CTkLabel(
            parent,
            text="",
            width=200,
            height=120,
            fg_color=("#2b2b2b", "#1a1a1a"),
        )
        thumb.grid(row=row, column=0, padx=8, pady=8)
        setattr(self, f"{prefix}thumbnail_label", thumb)
        setattr(self, f"_{prefix}thumb_photo", None)

    def _build_detection_section(self) -> None:
        row = 3
        self._section_header(self.left_panel, row, "DETECTION SETTINGS")
        row += 1

        self.conf_label = ctk.CTkLabel(
            self.left_panel,
            text="Detection Sensitivity: 0.40",
            font=BODY_FONT,
            anchor="w",
        )
        self.conf_label.grid(row=row, column=0, sticky="ew", padx=8)
        row += 1

        self.conf_slider = ctk.CTkSlider(
            self.left_panel,
            from_=0.1,
            to=0.9,
            number_of_steps=80,
            command=self._on_confidence_change,
        )
        self.conf_slider.set(0.4)
        self.conf_slider.grid(row=row, column=0, sticky="ew", padx=8, pady=4)
        row += 1

        detect_frame = ctk.CTkFrame(self.left_panel, fg_color="transparent")
        detect_frame.grid(row=row, column=0, sticky="ew", padx=8, pady=4)
        detect_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(detect_frame, text="Detect Every N Frames:", font=BODY_FONT).grid(
            row=0, column=0, sticky="w"
        )

        self.detect_every_var = tk.IntVar(value=5)
        self.detect_every_spin = ctk.CTkEntry(
            detect_frame, width=60, textvariable=self.detect_every_var
        )
        self.detect_every_spin.grid(row=0, column=1, sticky="e")
        row += 1

        self.blur_label = ctk.CTkLabel(
            self.left_panel, text="Blur Intensity: 25", font=BODY_FONT, anchor="w"
        )
        self.blur_label.grid(row=row, column=0, sticky="ew", padx=8, pady=(8, 0))
        row += 1

        self.blur_slider = ctk.CTkSlider(
            self.left_panel,
            from_=5,
            to=51,
            number_of_steps=23,
            command=self._on_blur_change,
        )
        self.blur_slider.set(25)
        self.blur_slider.grid(row=row, column=0, sticky="ew", padx=8, pady=4)
        row += 1

        ctk.CTkLabel(
            self.left_panel, text="Blur Shape:", font=BODY_FONT, anchor="w"
        ).grid(row=row, column=0, sticky="ew", padx=8, pady=(4, 0))
        row += 1

        shape_frame = ctk.CTkFrame(self.left_panel, fg_color="transparent")
        shape_frame.grid(row=row, column=0, sticky="ew", padx=8, pady=4)
        self.blur_shape_var = tk.StringVar(value="ellipse")

        for idx, (text, value) in enumerate(
            [("Ellipse", "ellipse"), ("Rectangle", "rectangle"), ("Pixelate", "pixelate")]
        ):
            ctk.CTkRadioButton(
                shape_frame,
                text=text,
                variable=self.blur_shape_var,
                value=value,
                font=BODY_FONT,
            ).grid(row=0, column=idx, padx=4)
        row += 1

        self.pad_label = ctk.CTkLabel(
            self.left_panel, text="Padding: 10 px", font=BODY_FONT, anchor="w"
        )
        self.pad_label.grid(row=row, column=0, sticky="ew", padx=8, pady=(8, 0))
        row += 1

        self.pad_slider = ctk.CTkSlider(
            self.left_panel,
            from_=0,
            to=50,
            number_of_steps=50,
            command=self._on_padding_change,
        )
        self.pad_slider.set(10)
        self.pad_slider.grid(row=row, column=0, sticky="ew", padx=8, pady=4)
        row += 1

        self.keep_audio_var = tk.BooleanVar(value=True)
        self.keep_audio_cb = ctk.CTkCheckBox(
            self.left_panel,
            text="Keep original audio",
            variable=self.keep_audio_var,
            font=BODY_FONT,
        )
        self.keep_audio_cb.grid(row=row, column=0, sticky="w", padx=8, pady=8)

    def _build_manual_section(self) -> None:
        row = 14
        self._section_header(self.left_panel, row, "MANUAL REGION")
        row += 1

        ctk.CTkLabel(
            self.left_panel,
            text="Draw on preview to add a manual blur zone",
            font=BODY_FONT,
            wraplength=280,
            anchor="w",
        ).grid(row=row, column=0, sticky="ew", padx=8, pady=2)
        row += 1

        self.clear_zones_btn = ctk.CTkButton(
            self.left_panel,
            text="Clear Manual Zones",
            corner_radius=8,
            command=self._clear_manual_zones,
        )
        self.clear_zones_btn.grid(row=row, column=0, sticky="ew", padx=8, pady=4)

    def _build_face_output_section(self) -> None:
        row = 17
        self._section_header(self.left_panel, row, "OUTPUT")
        row += 1

        out_frame = ctk.CTkFrame(self.left_panel, fg_color="transparent")
        out_frame.grid(row=row, column=0, sticky="ew", padx=8, pady=4)
        out_frame.grid_columnconfigure(0, weight=1)

        self.output_entry = ctk.CTkEntry(out_frame, placeholder_text="Output path")
        self.output_entry.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        ctk.CTkButton(
            out_frame,
            text="Browse",
            width=70,
            corner_radius=8,
            command=self._browse_output,
        ).grid(row=0, column=1)
        row += 1

        self.start_btn = ctk.CTkButton(
            self.left_panel,
            text="Start Processing",
            corner_radius=8,
            fg_color="#2d8a4e",
            hover_color="#236b3d",
            height=40,
            font=("Segoe UI", 13, "bold"),
            command=self._start_processing,
        )
        self.start_btn.grid(row=row, column=0, sticky="ew", padx=8, pady=(8, 4))
        row += 1

        self.cancel_btn = ctk.CTkButton(
            self.left_panel,
            text="Cancel",
            corner_radius=8,
            fg_color="#b33a3a",
            hover_color="#8f2e2e",
            command=self._cancel_processing,
        )
        self.cancel_btn.grid(row=row, column=0, sticky="ew", padx=8, pady=4)
        self.cancel_btn.grid_remove()

    def _build_face_preview(self) -> None:
        preview_frame = ctk.CTkFrame(self.right_panel)
        preview_frame.grid(row=0, column=0, sticky="nsew")
        preview_frame.grid_rowconfigure(0, weight=1)
        preview_frame.grid_columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(
            preview_frame, bg="black", highlightthickness=0, width=640, height=360
        )
        self.canvas.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)

        self.canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        self.canvas.bind("<ButtonPress-3>", self._on_canvas_right_click)
        self.canvas.bind("<Configure>", self._on_canvas_resize)

        self.overlay_label = ctk.CTkLabel(
            preview_frame,
            text="Frame 0 / 0  |  Faces detected: 0",
            font=BODY_FONT,
            anchor="w",
        )
        self.overlay_label.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 4))

    # ── Full Video Blur tab ────────────────────────────────────────

    def _build_full_video_tab(self) -> None:
        self.fv_left_panel = ctk.CTkScrollableFrame(self.full_tab, width=320, corner_radius=0)
        self.fv_left_panel.grid(row=0, column=0, rowspan=2, sticky="nsew", padx=(0, 4))
        self.fv_left_panel.grid_columnconfigure(0, weight=1)

        self.fv_right_panel = ctk.CTkFrame(self.full_tab, fg_color="transparent")
        self.fv_right_panel.grid(row=0, column=1, sticky="nsew", padx=8, pady=8)
        self.fv_right_panel.grid_rowconfigure(0, weight=1)
        self.fv_right_panel.grid_columnconfigure(0, weight=1)

        self.fv_progress_panel = ctk.CTkFrame(self.full_tab, fg_color="transparent")
        self.fv_progress_panel.grid(row=1, column=1, sticky="ew", padx=8, pady=(0, 8))
        self.fv_progress_panel.grid_columnconfigure(0, weight=1)

        self._build_video_input_section(self.fv_left_panel, self._open_video_full, "fv_")

        row = 3
        self._section_header(self.fv_left_panel, row, "BLUR SETTINGS")
        row += 1

        ctk.CTkLabel(
            self.fv_left_panel,
            text="Blur the entire frame of every video frame.",
            font=BODY_FONT,
            wraplength=280,
            anchor="w",
        ).grid(row=row, column=0, sticky="ew", padx=8, pady=2)
        row += 1

        self.fv_blur_label = ctk.CTkLabel(
            self.fv_left_panel,
            text="Blur Intensity: 25",
            font=BODY_FONT,
            anchor="w",
        )
        self.fv_blur_label.grid(row=row, column=0, sticky="ew", padx=8, pady=(8, 0))
        row += 1

        self.fv_blur_slider = ctk.CTkSlider(
            self.fv_left_panel,
            from_=5,
            to=51,
            number_of_steps=23,
            command=self._on_fv_blur_change,
        )
        self.fv_blur_slider.set(25)
        self.fv_blur_slider.grid(row=row, column=0, sticky="ew", padx=8, pady=4)
        row += 1

        self.fv_keep_audio_var = tk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            self.fv_left_panel,
            text="Keep original audio",
            variable=self.fv_keep_audio_var,
            font=BODY_FONT,
        ).grid(row=row, column=0, sticky="w", padx=8, pady=8)
        row += 1

        self._section_header(self.fv_left_panel, row, "OUTPUT")
        row += 1

        fv_out_frame = ctk.CTkFrame(self.fv_left_panel, fg_color="transparent")
        fv_out_frame.grid(row=row, column=0, sticky="ew", padx=8, pady=4)
        fv_out_frame.grid_columnconfigure(0, weight=1)

        self.fv_output_entry = ctk.CTkEntry(fv_out_frame, placeholder_text="Output path")
        self.fv_output_entry.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        ctk.CTkButton(
            fv_out_frame,
            text="Browse",
            width=70,
            corner_radius=8,
            command=self._browse_fv_output,
        ).grid(row=0, column=1)
        row += 1

        self.fv_apply_btn = ctk.CTkButton(
            self.fv_left_panel,
            text="Apply to All Frames",
            corner_radius=8,
            fg_color="#2d8a4e",
            hover_color="#236b3d",
            height=40,
            font=("Segoe UI", 13, "bold"),
            command=self._start_full_blur,
        )
        self.fv_apply_btn.grid(row=row, column=0, sticky="ew", padx=8, pady=(8, 4))
        row += 1

        self.fv_cancel_btn = ctk.CTkButton(
            self.fv_left_panel,
            text="Cancel",
            corner_radius=8,
            fg_color="#b33a3a",
            hover_color="#8f2e2e",
            command=self._cancel_processing,
        )
        self.fv_cancel_btn.grid(row=row, column=0, sticky="ew", padx=8, pady=4)
        self.fv_cancel_btn.grid_remove()

        preview_frame = ctk.CTkFrame(self.fv_right_panel)
        preview_frame.grid(row=0, column=0, sticky="nsew")
        preview_frame.grid_rowconfigure(0, weight=1)
        preview_frame.grid_columnconfigure(0, weight=1)

        self.fv_canvas = tk.Canvas(
            preview_frame, bg="black", highlightthickness=0, width=640, height=360
        )
        self.fv_canvas.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        self.fv_canvas.bind("<Configure>", self._on_fv_canvas_resize)

        self.fv_overlay_label = ctk.CTkLabel(
            preview_frame,
            text="Preview — first frame with blur applied",
            font=BODY_FONT,
            anchor="w",
        )
        self.fv_overlay_label.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 4))

        self._build_progress_section(self.fv_progress_panel, prefix="fv_")

    # ── Compress Video tab ─────────────────────────────────────────

    def _build_compress_tab(self) -> None:
        self.cmp_left_panel = ctk.CTkScrollableFrame(
            self.compress_tab, width=320, corner_radius=0
        )
        self.cmp_left_panel.grid(row=0, column=0, rowspan=2, sticky="nsew", padx=(0, 4))
        self.cmp_left_panel.grid_columnconfigure(0, weight=1)

        self.cmp_right_panel = ctk.CTkFrame(self.compress_tab, fg_color="transparent")
        self.cmp_right_panel.grid(row=0, column=1, sticky="nsew", padx=8, pady=8)
        self.cmp_right_panel.grid_rowconfigure(0, weight=1)
        self.cmp_right_panel.grid_columnconfigure(0, weight=1)

        self.cmp_progress_panel = ctk.CTkFrame(self.compress_tab, fg_color="transparent")
        self.cmp_progress_panel.grid(row=1, column=1, sticky="ew", padx=8, pady=(0, 8))
        self.cmp_progress_panel.grid_columnconfigure(0, weight=1)

        self._build_video_input_section(
            self.cmp_left_panel, self._open_video_compress, "cmp_"
        )

        row = 3
        self._section_header(self.cmp_left_panel, row, "TARGET SIZE")
        row += 1

        ctk.CTkLabel(
            self.cmp_left_panel,
            text="Compress the video to fit under a target file size.",
            font=BODY_FONT,
            wraplength=280,
            anchor="w",
        ).grid(row=row, column=0, sticky="ew", padx=8, pady=2)
        row += 1

        preset_frame = ctk.CTkFrame(self.cmp_left_panel, fg_color="transparent")
        preset_frame.grid(row=row, column=0, sticky="ew", padx=8, pady=4)
        preset_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(preset_frame, text="Preset:", font=BODY_FONT).grid(
            row=0, column=0, sticky="w"
        )
        self.cmp_preset_menu = ctk.CTkOptionMenu(
            preset_frame,
            values=["25 MB", "50 MB", "100 MB", "150 MB", "200 MB", "500 MB"],
            command=self._on_cmp_preset,
        )
        self.cmp_preset_menu.set("100 MB")
        self.cmp_preset_menu.grid(row=0, column=1, sticky="e")
        row += 1

        size_frame = ctk.CTkFrame(self.cmp_left_panel, fg_color="transparent")
        size_frame.grid(row=row, column=0, sticky="ew", padx=8, pady=4)
        size_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(size_frame, text="Target size (MB):", font=BODY_FONT).grid(
            row=0, column=0, sticky="w"
        )
        self.cmp_size_var = tk.StringVar(value="100")
        self.cmp_size_entry = ctk.CTkEntry(
            size_frame, width=80, textvariable=self.cmp_size_var
        )
        self.cmp_size_entry.grid(row=0, column=1, sticky="e")
        self.cmp_size_var.trace_add("write", lambda *_: self._update_cmp_estimate())
        row += 1

        self.cmp_info_label = ctk.CTkLabel(
            self.cmp_left_panel,
            text="Original: -- MB   Duration: --",
            font=BODY_FONT,
            wraplength=280,
            anchor="w",
        )
        self.cmp_info_label.grid(row=row, column=0, sticky="ew", padx=8, pady=(6, 0))
        row += 1

        self.cmp_bitrate_label = ctk.CTkLabel(
            self.cmp_left_panel,
            text="Estimated video bitrate: --",
            font=BODY_FONT,
            wraplength=280,
            anchor="w",
        )
        self.cmp_bitrate_label.grid(row=row, column=0, sticky="ew", padx=8, pady=(0, 4))
        row += 1

        self.cmp_keep_audio_var = tk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            self.cmp_left_panel,
            text="Keep audio (128 kbps)",
            variable=self.cmp_keep_audio_var,
            font=BODY_FONT,
            command=self._update_cmp_estimate,
        ).grid(row=row, column=0, sticky="w", padx=8, pady=8)
        row += 1

        self._section_header(self.cmp_left_panel, row, "OUTPUT")
        row += 1

        cmp_out_frame = ctk.CTkFrame(self.cmp_left_panel, fg_color="transparent")
        cmp_out_frame.grid(row=row, column=0, sticky="ew", padx=8, pady=4)
        cmp_out_frame.grid_columnconfigure(0, weight=1)

        self.cmp_output_entry = ctk.CTkEntry(cmp_out_frame, placeholder_text="Output path")
        self.cmp_output_entry.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        ctk.CTkButton(
            cmp_out_frame,
            text="Browse",
            width=70,
            corner_radius=8,
            command=self._browse_cmp_output,
        ).grid(row=0, column=1)
        row += 1

        self.cmp_apply_btn = ctk.CTkButton(
            self.cmp_left_panel,
            text="Compress Video",
            corner_radius=8,
            fg_color="#2d8a4e",
            hover_color="#236b3d",
            height=40,
            font=("Segoe UI", 13, "bold"),
            command=self._start_compress,
        )
        self.cmp_apply_btn.grid(row=row, column=0, sticky="ew", padx=8, pady=(8, 4))
        row += 1

        self.cmp_cancel_btn = ctk.CTkButton(
            self.cmp_left_panel,
            text="Cancel",
            corner_radius=8,
            fg_color="#b33a3a",
            hover_color="#8f2e2e",
            command=self._cancel_processing,
        )
        self.cmp_cancel_btn.grid(row=row, column=0, sticky="ew", padx=8, pady=4)
        self.cmp_cancel_btn.grid_remove()

        preview_frame = ctk.CTkFrame(self.cmp_right_panel)
        preview_frame.grid(row=0, column=0, sticky="nsew")
        preview_frame.grid_rowconfigure(0, weight=1)
        preview_frame.grid_columnconfigure(0, weight=1)

        self.cmp_canvas = tk.Canvas(
            preview_frame, bg="black", highlightthickness=0, width=640, height=360
        )
        self.cmp_canvas.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        self.cmp_canvas.bind("<Configure>", self._on_cmp_canvas_resize)

        self.cmp_overlay_label = ctk.CTkLabel(
            preview_frame,
            text="Preview — first frame",
            font=BODY_FONT,
            anchor="w",
        )
        self.cmp_overlay_label.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 4))

        self._build_progress_section(self.cmp_progress_panel, prefix="cmp_")

    def _build_progress_section(self, parent, prefix: str = "") -> None:
        bar = ctk.CTkProgressBar(parent)
        bar.set(0)
        bar.grid(row=0, column=0, sticky="ew", pady=(0, 4))

        status = ctk.CTkLabel(parent, text="Idle", font=BODY_FONT, anchor="w")
        status.grid(row=1, column=0, sticky="ew")

        info_frame = ctk.CTkFrame(parent, fg_color="transparent")
        info_frame.grid(row=2, column=0, sticky="ew", pady=(4, 0))
        info_frame.grid_columnconfigure(0, weight=1)
        info_frame.grid_columnconfigure(1, weight=1)

        eta = ctk.CTkLabel(
            info_frame,
            text="Estimated time remaining: --",
            font=BODY_FONT,
            anchor="w",
        )
        eta.grid(row=0, column=0, sticky="w")

        speed = ctk.CTkLabel(info_frame, text="0.0 fps", font=BODY_FONT, anchor="e")
        speed.grid(row=0, column=1, sticky="e")

        setattr(self, f"{prefix}progress_bar", bar)
        setattr(self, f"{prefix}status_label", status)
        setattr(self, f"{prefix}eta_label", eta)
        setattr(self, f"{prefix}speed_label", speed)

    # ── Shared video loading ───────────────────────────────────────

    def _load_video(self, path: str) -> None:
        frame = load_first_frame(path)
        if frame is None:
            messagebox.showerror("Error", "Could not open the selected video file.")
            return

        self.input_path = path
        self.original_frame = frame
        self.frame_width, self.frame_height, _, self.total_frames = get_video_info(path)

        face_out = str(default_output_path(path))
        full_out = str(default_full_blur_output_path(path))
        cmp_out = str(default_compressed_output_path(path))

        self.output_path = face_out
        self.output_entry.delete(0, "end")
        self.output_entry.insert(0, face_out)

        self.fv_output_entry.delete(0, "end")
        self.fv_output_entry.insert(0, full_out)

        self.cmp_output_entry.delete(0, "end")
        self.cmp_output_entry.insert(0, cmp_out)

        name = Path(path).name
        self.filename_label.configure(text=name)
        self.fv_filename_label.configure(text=name)
        self.cmp_filename_label.configure(text=name)

        self._update_thumbnail(frame, self.thumbnail_label, "_thumb_photo")
        self._update_thumbnail(frame, self.fv_thumbnail_label, "_fv_thumb_photo")
        self._update_thumbnail(frame, self.cmp_thumbnail_label, "_cmp_thumb_photo")

        self.detected_faces = []
        # Only load the (slow) face model when the Face Blur tab is active.
        if self.tabview.get() == "Face Blur":
            self._run_preview_detection()
        self._refresh_preview()
        self._refresh_full_preview()
        self._refresh_compress_preview()
        self._update_cmp_estimate()

        self.status_label.configure(text="Video loaded — ready to process")
        self.fv_status_label.configure(text="Video loaded — adjust blur and click Apply")
        self.cmp_status_label.configure(text="Video loaded — set target size and compress")

    def _on_tab_changed(self) -> None:
        # Lazily run face detection the first time the user opens the Face Blur tab.
        if (
            self.tabview.get() == "Face Blur"
            and self.original_frame is not None
            and not self.detected_faces
            and not self._processing
        ):
            self._run_preview_detection()

    def _open_video(self) -> None:
        path = filedialog.askopenfilename(title="Select Video", filetypes=VIDEO_TYPES)
        if path:
            self._load_video(path)

    def _open_video_full(self) -> None:
        path = filedialog.askopenfilename(title="Select Video", filetypes=VIDEO_TYPES)
        if path:
            self._load_video(path)

    def _open_video_compress(self) -> None:
        path = filedialog.askopenfilename(title="Select Video", filetypes=VIDEO_TYPES)
        if path:
            self._load_video(path)

    # ── Compress handlers ──────────────────────────────────────────

    def _on_cmp_preset(self, value: str) -> None:
        digits = "".join(ch for ch in value if ch.isdigit())
        if digits:
            self.cmp_size_var.set(digits)

    def _get_cmp_target_mb(self) -> Optional[float]:
        try:
            mb = float(self.cmp_size_var.get().strip())
        except (ValueError, AttributeError):
            return None
        return mb if mb > 0 else None

    def _update_cmp_estimate(self) -> None:
        if not self.input_path:
            return
        try:
            orig_mb = Path(self.input_path).stat().st_size / (1000 * 1000)
        except OSError:
            orig_mb = 0.0
        duration = get_video_duration(self.input_path)
        mins, secs = divmod(int(duration), 60)
        self.cmp_info_label.configure(
            text=f"Original: {orig_mb:.1f} MB   Duration: {mins}m {secs}s",
        )

        target_mb = self._get_cmp_target_mb()
        if target_mb is None or duration <= 0:
            self.cmp_bitrate_label.configure(text="Estimated video bitrate: --")
            return

        audio_kbps = 128 if self.cmp_keep_audio_var.get() else 0
        target_bits = target_mb * 8 * 1000 * 1000 * 0.92
        usable = max(0.0, target_bits - audio_kbps * 1000 * duration)
        video_kbps = int(max(100, (usable / duration) / 1000))
        self.cmp_bitrate_label.configure(
            text=f"Estimated video bitrate: ~{video_kbps} kbps",
        )

    def _browse_cmp_output(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Save Compressed Video",
            defaultextension=".mp4",
            filetypes=[("MP4 video", "*.mp4"), ("All files", "*.*")],
        )
        if path:
            self.cmp_output_entry.delete(0, "end")
            self.cmp_output_entry.insert(0, path)

    def _on_cmp_canvas_resize(self, event: tk.Event) -> None:
        if self.original_frame is not None and not self._processing:
            self._refresh_compress_preview()

    def _refresh_compress_preview(self, frame: Optional[np.ndarray] = None) -> None:
        if frame is None:
            if self.original_frame is None:
                return
            display = self.original_frame
        else:
            display = frame
        self._cmp_display_scale, self._cmp_display_offset, photo = self._render_to_canvas(
            self.cmp_canvas, display, 1.0, (0, 0)
        )
        self._cmp_photo_image = photo

    def _start_compress(self) -> None:
        if self._processing:
            return
        if not self.input_path:
            messagebox.showwarning("No Video", "Please open a video file first.")
            return
        if not ffmpeg_available():
            messagebox.showerror(
                "ffmpeg Required",
                "ffmpeg is required for compression but was not found on PATH.",
            )
            return
        target_mb = self._get_cmp_target_mb()
        if target_mb is None:
            messagebox.showwarning(
                "Invalid Size", "Please enter a valid target size in MB."
            )
            return
        output = self.cmp_output_entry.get().strip()
        if not output:
            messagebox.showwarning("No Output", "Please specify an output path.")
            return
        if os.path.abspath(output) == os.path.abspath(self.input_path):
            messagebox.showwarning(
                "Invalid Output", "Output path must differ from the input file."
            )
            return

        settings = CompressSettings(
            input_path=self.input_path,
            output_path=output,
            target_mb=target_mb,
            keep_audio=self.cmp_keep_audio_var.get(),
        )
        self._begin_processing(
            "compress", self.cmp_apply_btn, self.cmp_cancel_btn, self.cmp_open_btn
        )

        self._worker = threading.Thread(
            target=lambda: VideoCompressor(
                settings, self._progress_queue, self._cancel_event
            ).process(),
            daemon=True,
        )
        self._worker.start()

    def _update_thumbnail(self, frame: np.ndarray, label: ctk.CTkLabel, attr: str) -> None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb).resize((200, 120), Image.Resampling.LANCZOS)
        photo = ctk.CTkImage(light_image=img, dark_image=img, size=(200, 120))
        setattr(self, attr, photo)
        label.configure(image=photo, text="")

    # ── Face blur handlers ─────────────────────────────────────────

    def _get_confidence(self) -> float:
        return round(float(self.conf_slider.get()), 2)

    def _on_confidence_change(self, value: float) -> None:
        conf = round(value, 2)
        self.conf_label.configure(text=f"Detection Sensitivity: {conf:.2f}")
        if self.original_frame is not None and not self._processing:
            self._run_preview_detection()

    def _on_blur_change(self, value: float) -> None:
        kernel = int(value)
        if kernel % 2 == 0:
            kernel += 1 if kernel < 51 else -1
        self.blur_slider.set(kernel)
        self.blur_label.configure(text=f"Blur Intensity: {kernel}")

    def _on_padding_change(self, value: float) -> None:
        self.pad_label.configure(text=f"Padding: {int(value)} px")

    def _run_preview_detection(self) -> None:
        if self.original_frame is None:
            return

        def worker() -> None:
            try:
                if self._detector is None:
                    self.after(0, lambda: self.status_label.configure(text="Loading model..."))
                    self._detector = FaceDetector(confidence_threshold=self._get_confidence())
                self._detector.set_confidence(self._get_confidence())
                detections = self._detector.detect(self.original_frame)
                faces = [d[:4] for d in detections]
                self.after(0, lambda: self._set_detected_faces(faces))
            except Exception as exc:
                self.after(
                    0,
                    lambda: messagebox.showerror(
                        "Model Error",
                        f"Face detection model failed to load:\n{exc}\n\n"
                        "Internet is required on first run to download models.",
                    ),
                )

        if self._detect_thread and self._detect_thread.is_alive():
            return
        self._detect_thread = threading.Thread(target=worker, daemon=True)
        self._detect_thread.start()

    def _set_detected_faces(self, faces: List[BBox]) -> None:
        self.detected_faces = faces
        if not self._processing:
            self._refresh_preview()

    def _clear_manual_zones(self) -> None:
        self.manual_zones.clear()
        self._refresh_preview()

    def _browse_output(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Save Output Video",
            defaultextension=".mp4",
            filetypes=[("MP4 video", "*.mp4"), ("All files", "*.*")],
        )
        if path:
            self.output_path = path
            self.output_entry.delete(0, "end")
            self.output_entry.insert(0, path)

    def _canvas_to_frame_coords(self, canvas_x: float, canvas_y: float) -> Tuple[int, int]:
        offset_x, offset_y = self._display_offset
        x = (canvas_x - offset_x) / self._display_scale
        y = (canvas_y - offset_y) / self._display_scale
        return int(max(0, min(self.frame_width, x))), int(max(0, min(self.frame_height, y)))

    def _frame_to_canvas_coords(self, frame_x: int, frame_y: int) -> Tuple[int, int]:
        offset_x, offset_y = self._display_offset
        return (
            int(frame_x * self._display_scale + offset_x),
            int(frame_y * self._display_scale + offset_y),
        )

    def _on_canvas_press(self, event: tk.Event) -> None:
        if self._processing or self.original_frame is None:
            return
        self._draw_start = (event.x, event.y)
        if self._draw_rect_id:
            self.canvas.delete(self._draw_rect_id)
        self._draw_rect_id = self.canvas.create_rectangle(
            event.x, event.y, event.x, event.y,
            outline="#ffcc00", dash=(4, 4), width=2,
        )

    def _on_canvas_drag(self, event: tk.Event) -> None:
        if self._draw_start is None or self._draw_rect_id is None:
            return
        x0, y0 = self._draw_start
        self.canvas.coords(self._draw_rect_id, x0, y0, event.x, event.y)

    def _on_canvas_release(self, event: tk.Event) -> None:
        if self._draw_start is None or self.original_frame is None:
            return
        x0, y0 = self._draw_start
        x1, y1 = event.x, event.y
        self._draw_start = None
        if self._draw_rect_id:
            self.canvas.delete(self._draw_rect_id)
            self._draw_rect_id = None
        if abs(x1 - x0) < 5 or abs(y1 - y0) < 5:
            return
        fx0, fy0 = self._canvas_to_frame_coords(min(x0, x1), min(y0, y1))
        fx1, fy1 = self._canvas_to_frame_coords(max(x0, x1), max(y0, y1))
        if fx1 > fx0 and fy1 > fy0:
            self.manual_zones.append((fx0, fy0, fx1, fy1))
            self._refresh_preview()

    def _on_canvas_right_click(self, event: tk.Event) -> None:
        if self._processing or not self.manual_zones:
            return
        fx, fy = self._canvas_to_frame_coords(event.x, event.y)
        for idx, (x1, y1, x2, y2) in enumerate(self.manual_zones):
            if x1 <= fx <= x2 and y1 <= fy <= y2:
                del self.manual_zones[idx]
                self._refresh_preview()
                break

    def _on_canvas_resize(self, event: tk.Event) -> None:
        if self.original_frame is not None and not self._processing:
            self._refresh_preview()

    def _refresh_preview(self, frame: Optional[np.ndarray] = None) -> None:
        if frame is None:
            if self.original_frame is None:
                return
            display = self.original_frame.copy()
            for bbox in self.detected_faces:
                draw_bbox(display, bbox, color=(0, 255, 0), thickness=2)
            for zone in self.manual_zones:
                draw_bbox(display, zone, color=(0, 255, 255), thickness=2)
        else:
            display = frame

        self._display_scale, self._display_offset, photo = self._render_to_canvas(
            self.canvas, display, self._display_scale, self._display_offset
        )
        self._photo_image = photo

        for zone in self.manual_zones:
            x1, y1 = self._frame_to_canvas_coords(zone[0], zone[1])
            x2, y2 = self._frame_to_canvas_coords(zone[2], zone[3])
            self.canvas.create_rectangle(x1, y1, x2, y2, outline="#ffcc00", dash=(4, 4), width=2)

        frame_num = 1 if self.original_frame is not None else 0
        total = self.total_frames or 0
        self.overlay_label.configure(
            text=f"Frame {frame_num} / {total}  |  Faces detected: {len(self.detected_faces)}",
        )

    def _render_to_canvas(
        self,
        canvas: tk.Canvas,
        display: np.ndarray,
        _scale: float,
        _offset: Tuple[int, int],
    ) -> Tuple[float, Tuple[int, int], ImageTk.PhotoImage]:
        canvas_w = max(640, canvas.winfo_width())
        canvas_h = max(360, canvas.winfo_height())
        h, w = display.shape[:2]
        scale = min(canvas_w / w, canvas_h / h)
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        offset = ((canvas_w - new_w) // 2, (canvas_h - new_h) // 2)

        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb).resize((new_w, new_h), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(img)

        canvas.delete("all")
        canvas.create_image(offset[0], offset[1], anchor="nw", image=photo)
        return scale, offset, photo

    def _get_settings(self) -> ProcessingSettings:
        blur_val = int(self.blur_slider.get())
        if blur_val % 2 == 0:
            blur_val += 1 if blur_val < 51 else -1
        try:
            detect_every = int(self.detect_every_var.get())
        except tk.TclError:
            detect_every = 5
        return ProcessingSettings(
            input_path=self.input_path or "",
            output_path=self.output_entry.get().strip(),
            confidence=self._get_confidence(),
            detect_every_n=max(1, detect_every),
            blur_intensity=blur_val,
            blur_shape=self.blur_shape_var.get(),
            padding=int(self.pad_slider.get()),
            keep_audio=self.keep_audio_var.get(),
            manual_zones=list(self.manual_zones),
        )

    def _start_processing(self) -> None:
        if self._processing:
            return
        if not self.input_path:
            messagebox.showwarning("No Video", "Please open a video file first.")
            return
        settings = self._get_settings()
        if not settings.output_path:
            messagebox.showwarning("No Output", "Please specify an output path.")
            return
        if settings.keep_audio and not ffmpeg_available():
            if not messagebox.askyesno(
                "ffmpeg Not Found",
                "ffmpeg is not on your PATH. Audio will not be preserved.\n\n"
                "Continue with video-only output?",
            ):
                return
        self._begin_processing("face", self.start_btn, self.cancel_btn, self.open_btn)

        self._worker = threading.Thread(
            target=lambda: VideoProcessor(
                settings, self._progress_queue, self._cancel_event
            ).process(),
            daemon=True,
        )
        self._worker.start()

    # ── Full video blur handlers ───────────────────────────────────

    def _get_fv_blur_intensity(self) -> int:
        val = int(self.fv_blur_slider.get())
        if val % 2 == 0:
            val += 1 if val < 51 else -1
        return val

    def _on_fv_blur_change(self, value: float) -> None:
        kernel = int(value)
        if kernel % 2 == 0:
            kernel += 1 if kernel < 51 else -1
        self.fv_blur_slider.set(kernel)
        self.fv_blur_label.configure(text=f"Blur Intensity: {kernel}")
        if self.original_frame is not None and not self._processing:
            self._refresh_full_preview()

    def _on_fv_canvas_resize(self, event: tk.Event) -> None:
        if self.original_frame is not None and not self._processing:
            self._refresh_full_preview()

    def _refresh_full_preview(self, frame: Optional[np.ndarray] = None) -> None:
        if frame is None:
            if self.original_frame is None:
                return
            display = blur_full_frame(self.original_frame, self._get_fv_blur_intensity())
        else:
            display = frame

        self._fv_display_scale, self._fv_display_offset, photo = self._render_to_canvas(
            self.fv_canvas, display, self._fv_display_scale, self._fv_display_offset
        )
        self._fv_photo_image = photo

        intensity = self._get_fv_blur_intensity()
        self.fv_overlay_label.configure(
            text=f"Preview — blur intensity {intensity} on first frame",
        )

    def _browse_fv_output(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Save Blurred Video",
            defaultextension=".mp4",
            filetypes=[("MP4 video", "*.mp4"), ("All files", "*.*")],
        )
        if path:
            self.fv_output_entry.delete(0, "end")
            self.fv_output_entry.insert(0, path)

    def _start_full_blur(self) -> None:
        if self._processing:
            return
        if not self.input_path:
            messagebox.showwarning("No Video", "Please open a video file first.")
            return
        output = self.fv_output_entry.get().strip()
        if not output:
            messagebox.showwarning("No Output", "Please specify an output path.")
            return
        if self.fv_keep_audio_var.get() and not ffmpeg_available():
            if not messagebox.askyesno(
                "ffmpeg Not Found",
                "ffmpeg is not on your PATH. Audio will not be preserved.\n\n"
                "Continue with video-only output?",
            ):
                return

        settings = FullVideoBlurSettings(
            input_path=self.input_path,
            output_path=output,
            blur_intensity=self._get_fv_blur_intensity(),
            keep_audio=self.fv_keep_audio_var.get(),
        )
        self._begin_processing(
            "full_blur", self.fv_apply_btn, self.fv_cancel_btn, self.fv_open_btn
        )

        self._worker = threading.Thread(
            target=lambda: FullVideoBlurProcessor(
                settings, self._progress_queue, self._cancel_event
            ).process(),
            daemon=True,
        )
        self._worker.start()

    def _begin_processing(self, mode: str, start_btn, cancel_btn, open_btn) -> None:
        self._processing = True
        self._processing_mode = mode
        self._cancel_event.clear()

        widgets = self._widgets_for_mode(mode)
        widgets["bar"].set(0)
        widgets["status"].configure(text="Starting...")

        start_btn.configure(state="disabled")
        cancel_btn.grid()

        # Disable all "Open Video" buttons while a job runs.
        for btn in (self.open_btn, self.fv_open_btn, self.cmp_open_btn):
            btn.configure(state="disabled")

    def _cancel_processing(self) -> None:
        self._cancel_event.set()
        self._widgets_for_mode(self._processing_mode)["status"].configure(
            text="Cancelling..."
        )

    # ── Progress queue ─────────────────────────────────────────────

    def _poll_queue(self) -> None:
        try:
            while True:
                self._handle_queue_message(self._progress_queue.get_nowait())
        except queue.Empty:
            pass
        self.after(50, self._poll_queue)

    def _handle_queue_message(self, msg: dict) -> None:
        mode = msg.get("mode", "face")
        if mode != self._processing_mode and msg.get("type") not in ("warning",):
            return

        widgets = self._widgets_for_mode(mode)
        event_type = msg.get("type")

        if event_type == "status":
            widgets["status"].configure(text=msg.get("message", ""))

        elif event_type == "warning":
            widgets["status"].configure(text=msg.get("message", ""))
            messagebox.showwarning("Warning", msg.get("message", ""))

        elif event_type == "progress":
            progress = min(1.0, max(0.0, msg.get("progress", 0.0)))
            widgets["bar"].set(progress)

            frame = msg.get("frame", 0)
            total = msg.get("total", 0)
            fps = msg.get("fps", 0.0)
            widgets["speed"].configure(text=f"{fps:.1f} fps")

            eta_sec = msg.get("eta_sec", 0.0)
            if eta_sec > 0:
                mins, secs = divmod(int(eta_sec), 60)
                widgets["eta"].configure(
                    text=f"Estimated time remaining: {mins} min {secs} sec"
                )
            else:
                widgets["eta"].configure(text="Estimated time remaining: --")

            widgets["status"].configure(text=msg.get("message", ""))

            if mode == "face":
                faces = msg.get("face_count", 0)
                self.overlay_label.configure(
                    text=f"Frame {frame} / {total}  |  Faces detected: {faces}",
                )
                preview = msg.get("preview")
                if preview is not None:
                    self._refresh_preview(preview)
            elif mode == "full_blur":
                self.fv_overlay_label.configure(
                    text=f"Processing frame {frame} / {total}",
                )
                preview = msg.get("preview")
                if preview is not None:
                    self._refresh_full_preview(preview)
            else:
                self.cmp_overlay_label.configure(
                    text=f"Compressing frame {frame} / {total}",
                )

        elif event_type == "done":
            self._finish_processing()
            path = msg.get("output_path", "")
            widgets["bar"].set(1.0)
            widgets["status"].configure(
                text=msg.get("message", f"Done! Saved to: {path}")
            )
            messagebox.showinfo("Complete", f"Video saved to:\n{path}")

        elif event_type == "error":
            self._finish_processing()
            widgets["status"].configure(
                text=f"Error: {msg.get('message', 'Unknown error')}"
            )
            messagebox.showerror("Error", msg.get("message", "An error occurred."))

        elif event_type == "cancelled":
            self._finish_processing()
            widgets["status"].configure(text="Cancelled")
            widgets["bar"].set(0)

    def _widgets_for_mode(self, mode: str) -> dict:
        if mode == "full_blur":
            return {
                "bar": self.fv_progress_bar,
                "status": self.fv_status_label,
                "eta": self.fv_eta_label,
                "speed": self.fv_speed_label,
            }
        if mode == "compress":
            return {
                "bar": self.cmp_progress_bar,
                "status": self.cmp_status_label,
                "eta": self.cmp_eta_label,
                "speed": self.cmp_speed_label,
            }
        return {
            "bar": self.progress_bar,
            "status": self.status_label,
            "eta": self.eta_label,
            "speed": self.speed_label,
        }

    def _finish_processing(self) -> None:
        mode = self._processing_mode
        self._processing = False

        self.start_btn.configure(state="normal")
        self.open_btn.configure(state="normal")
        self.cancel_btn.grid_remove()

        self.fv_apply_btn.configure(state="normal")
        self.fv_open_btn.configure(state="normal")
        self.fv_cancel_btn.grid_remove()

        self.cmp_apply_btn.configure(state="normal")
        self.cmp_open_btn.configure(state="normal")
        self.cmp_cancel_btn.grid_remove()

        if self.original_frame is not None:
            if mode == "face":
                self._refresh_preview()
            elif mode == "full_blur":
                self._refresh_full_preview()
            else:
                self._refresh_compress_preview()


def run_app() -> None:
    """Launch the Face Blur Studio GUI."""
    app = FaceBlurApp()
    app.mainloop()
