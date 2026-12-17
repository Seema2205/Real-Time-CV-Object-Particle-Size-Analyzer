from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd


@dataclass
class AnalysisResult:
    particles: pd.DataFrame
    overlay_rgb: np.ndarray
    threshold_value: int | None


def _threshold(gray: np.ndarray, value: int | None, dark_foreground: bool) -> tuple[np.ndarray, int]:
    mode = cv2.THRESH_BINARY_INV if dark_foreground else cv2.THRESH_BINARY
    if value is None:
        actual, mask = cv2.threshold(gray, 0, 255, mode | cv2.THRESH_OTSU)
        return mask, int(actual)
    _, mask = cv2.threshold(gray, int(value), 255, mode)
    return mask, int(value)


def _watershed_labels(image_bgr: np.ndarray, foreground: np.ndarray, peak_ratio: float) -> np.ndarray:
    kernel = np.ones((3, 3), np.uint8)
    sure_bg = cv2.dilate(foreground, kernel, iterations=2)
    distance = cv2.distanceTransform(foreground, cv2.DIST_L2, 5)
    peak_cutoff = max(1.0, float(distance.max()) * peak_ratio)
    _, sure_fg = cv2.threshold(distance, peak_cutoff, 255, 0)
    sure_fg = sure_fg.astype(np.uint8)
    unknown = cv2.subtract(sure_bg, sure_fg)
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    cv2.watershed(image_bgr.copy(), markers)
    return markers


def _shape_metrics(mask: np.ndarray) -> dict[str, float] | None:
    area = float(cv2.countNonZero(mask))
    if area <= 0:
        return None
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    moments = cv2.moments(contour)
    if moments["m00"]:
        cx, cy = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
    else:
        ys, xs = np.where(mask > 0)
        cx, cy = float(xs.mean()), float(ys.mean())
    if len(contour) >= 5:
        (_, _), (axis_a, axis_b), _ = cv2.fitEllipse(contour)
        major, minor = max(axis_a, axis_b), max(1e-6, min(axis_a, axis_b))
    else:
        _, _, width, height = cv2.boundingRect(contour)
        major, minor = float(max(width, height)), float(max(1, min(width, height)))
    return {
        "area_px2": area,
        "equivalent_diameter_px": float(np.sqrt(4 * area / np.pi)),
        "major_axis_px": float(major),
        "minor_axis_px": float(minor),
        "aspect_ratio": float(major / minor),
        "centroid_x_px": float(cx),
        "centroid_y_px": float(cy),
    }


def _make_result(
    image_rgb: np.ndarray,
    records: list[dict[str, float]],
    masks: list[np.ndarray],
    threshold_value: int | None,
) -> AnalysisResult:
    order = sorted(range(len(records)), key=lambda i: (records[i]["centroid_y_px"], records[i]["centroid_x_px"]))
    rows: list[dict[str, float | int]] = []
    overlay = image_rgb.copy()
    for particle_id, index in enumerate(order, start=1):
        row = {"particle_id": particle_id, **records[index]}
        rows.append(row)
        mask = masks[index]
        color = ((particle_id * 67) % 205 + 50, (particle_id * 113) % 205 + 50, (particle_id * 157) % 205 + 50)
        tint = np.zeros_like(overlay)
        tint[mask > 0] = color
        overlay = cv2.addWeighted(overlay, 0.72, tint, 0.28, 0)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, color, 1)
        x, y = int(row["centroid_x_px"]), int(row["centroid_y_px"])
        cv2.putText(overlay, str(particle_id), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return AnalysisResult(pd.DataFrame(rows), overlay, threshold_value)


def analyze_image(
    image_rgb: np.ndarray,
    method: str = "watershed",
    threshold: int | None = None,
    dark_foreground: bool = True,
    min_area: float = 30,
    morphology_kernel_size: int = 3,
    morphology_iterations: int = 1,
    watershed_peak_ratio: float = 0.35,
) -> AnalysisResult:
    """Segment particles and compute basic 2D geometric measurements."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image with three color channels.")
    if morphology_kernel_size < 1 or morphology_kernel_size % 2 == 0:
        raise ValueError("Morphology kernel size must be a positive odd number.")
    if morphology_iterations < 0:
        raise ValueError("Morphology iterations cannot be negative.")
    if not 0 < watershed_peak_ratio <= 1:
        raise ValueError("Watershed peak ratio must be greater than zero and at most one.")
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    foreground, used_threshold = _threshold(gray, threshold, dark_foreground)
    if morphology_iterations:
        kernel = np.ones((morphology_kernel_size, morphology_kernel_size), np.uint8)
        foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, kernel, iterations=morphology_iterations)

    records: list[dict[str, float | int]] = []
    masks: list[np.ndarray] = []
    if method == "watershed":
        labels = _watershed_labels(image_bgr, foreground, watershed_peak_ratio)
        for label in np.unique(labels):
            if label <= 1:
                continue
            mask = (labels == label).astype(np.uint8) * 255
            metrics = _shape_metrics(mask)
            if metrics is not None and metrics["area_px2"] >= min_area:
                records.append(metrics)
                masks.append(mask)
    elif method == "contours":
        contours, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            mask = np.zeros(foreground.shape, dtype=np.uint8)
            cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
            metrics = _shape_metrics(mask)
            if metrics is not None and metrics["area_px2"] >= min_area:
                records.append(metrics)
                masks.append(mask)
    else:
        raise ValueError("method must be 'watershed' or 'contours'.")

    return _make_result(image_rgb, records, masks, used_threshold)


def analyze_yolo_image(
    image_rgb: np.ndarray,
    model: object,
    confidence: float = 0.25,
    min_area: float = 30,
) -> AnalysisResult:
    """Measure each instance mask returned by a YOLO segmentation model."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image with three color channels.")
    predictions = model.predict(source=image_rgb, conf=confidence, verbose=False)
    records: list[dict[str, float]] = []
    masks: list[np.ndarray] = []
    if predictions and predictions[0].masks is not None:
        height, width = image_rgb.shape[:2]
        for prediction_mask in predictions[0].masks.data:
            mask_array = prediction_mask.detach().cpu().numpy()
            mask_array = cv2.resize(mask_array, (width, height), interpolation=cv2.INTER_NEAREST)
            mask = (mask_array > 0.5).astype(np.uint8) * 255
            metrics = _shape_metrics(mask)
            if metrics is not None and metrics["area_px2"] >= min_area:
                records.append(metrics)
                masks.append(mask)
    return _make_result(image_rgb, records, masks, None)
