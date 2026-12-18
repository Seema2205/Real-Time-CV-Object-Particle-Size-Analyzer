from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from .pipeline import AnalysisResult


@dataclass
class BatchAnalysisResult:
    particles: pd.DataFrame
    image_summary: pd.DataFrame
    overlays: list[tuple[str, np.ndarray, int | None]]


def analyze_image_batch(
    images: Iterable[tuple[str, np.ndarray]],
    analyze_frame: Callable[[np.ndarray], AnalysisResult],
) -> BatchAnalysisResult:
    """Analyze named RGB images and combine their particle measurements."""
    particle_tables: list[pd.DataFrame] = []
    summary_rows: list[dict[str, str | int]] = []
    overlays: list[tuple[str, np.ndarray, int | None]] = []

    for image_number, (filename, image_rgb) in enumerate(images, start=1):
        result = analyze_frame(image_rgb)
        summary_rows.append({
            "image_number": image_number,
            "source_image": filename,
            "particle_count": len(result.particles),
            "threshold_value": result.threshold_value,
        })
        if not result.particles.empty:
            measurements = result.particles.copy()
            measurements.insert(0, "source_image", filename)
            measurements.insert(1, "image_number", image_number)
            measurements.insert(2, "threshold_value", result.threshold_value)
            particle_tables.append(measurements)
        overlays.append((filename, result.overlay_rgb, result.threshold_value))

    particles = pd.concat(particle_tables, ignore_index=True) if particle_tables else pd.DataFrame()
    return BatchAnalysisResult(
        particles=particles,
        image_summary=pd.DataFrame(summary_rows),
        overlays=overlays,
    )
