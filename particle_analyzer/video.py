from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from .pipeline import AnalysisResult


@dataclass
class VideoAnalysisResult:
    particles: pd.DataFrame
    frame_summary: pd.DataFrame
    preview_frames: list[tuple[float, np.ndarray]]
    source_fps: float
    source_frame_count: int
    processed_frame_count: int
    duration_seconds: float


def analyze_video_bytes(
    video_bytes: bytes,
    analyze_frame: Callable[[np.ndarray], AnalysisResult],
    frame_interval_seconds: float = 1.0,
    max_frames: int = 30,
    filename: str = "video.mp4",
) -> VideoAnalysisResult:
    """Sample a video and run the selected image analyzer on each sampled frame."""
    if not video_bytes:
        raise ValueError("The uploaded video is empty.")
    if frame_interval_seconds <= 0:
        raise ValueError("Frame interval must be greater than zero.")
    if max_frames < 1:
        raise ValueError("At least one video frame must be analyzed.")

    suffix = Path(filename).suffix.lower()
    if suffix not in {".mp4", ".mov", ".avi", ".mkv", ".webm"}:
        suffix = ".mp4"

    temp_path = None
    capture = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
            temp_file.write(video_bytes)
            temp_path = temp_file.name

        capture = cv2.VideoCapture(temp_path)
        if not capture.isOpened():
            raise ValueError("OpenCV could not open this video. Try an MP4 encoded with H.264.")

        source_fps = float(capture.get(cv2.CAP_PROP_FPS))
        if source_fps <= 0:
            source_fps = 30.0
        source_frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_seconds = source_frame_count / source_fps if source_frame_count > 0 else 0.0
        frame_step = max(1, int(round(source_fps * frame_interval_seconds)))

        particle_tables: list[pd.DataFrame] = []
        frame_rows: list[dict[str, float | int]] = []
        preview_frames: list[tuple[float, np.ndarray]] = []
        frame_number = 0
        processed_count = 0

        while processed_count < max_frames:
            ok, frame_bgr = capture.read()
            if not ok:
                break
            if frame_number % frame_step == 0:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                result = analyze_frame(frame_rgb)
                timestamp = frame_number / source_fps
                count = len(result.particles)
                frame_rows.append({
                    "frame_number": frame_number,
                    "time_seconds": timestamp,
                    "particle_count": count,
                    "threshold_value": result.threshold_value,
                })
                if count:
                    table = result.particles.copy()
                    table.insert(0, "time_seconds", timestamp)
                    table.insert(0, "frame_number", frame_number)
                    table.insert(2, "threshold_value", result.threshold_value)
                    particle_tables.append(table)
                if len(preview_frames) < 4:
                    preview_frames.append((timestamp, result.overlay_rgb))
                processed_count += 1
            frame_number += 1

        particles = pd.concat(particle_tables, ignore_index=True) if particle_tables else pd.DataFrame()
        return VideoAnalysisResult(
            particles=particles,
            frame_summary=pd.DataFrame(frame_rows),
            preview_frames=preview_frames,
            source_fps=source_fps,
            source_frame_count=source_frame_count,
            processed_frame_count=processed_count,
            duration_seconds=duration_seconds,
        )
    finally:
        if capture is not None:
            capture.release()
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)
