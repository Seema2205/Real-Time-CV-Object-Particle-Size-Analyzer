from __future__ import annotations

import io
import os
import tempfile
import zipfile

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

from particle_analyzer import analyze_image, analyze_image_batch, analyze_video_bytes, analyze_yolo_image


st.set_page_config(page_title="ParticleScope", layout="wide")


@st.cache_resource(show_spinner=False)
def load_yolo_model(weights: bytes):
    from ultralytics import YOLO

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as temp_file:
            temp_file.write(weights)
            temp_path = temp_file.name
        return YOLO(temp_path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1400px;}
    [data-testid="stMetric"] {background: #101d2b; border: 1px solid #23364b; padding: 1rem; border-radius: 12px;}
    </style>
    """,
    unsafe_allow_html=True,
)
st.title(" ParticleScope")
st.caption("Computer vision for particle counting, sizing, and size distribution analysis.")

with st.sidebar:
    st.header("Analysis settings")
    input_kind = st.radio("Input", ["Image", "Video"])
    if input_kind == "Video":
        frame_interval = st.slider("Seconds between sampled frames", 0.25, 10.0, 1.0, 0.25)
        max_video_frames = st.slider("Maximum frames to analyze", 1, 120, 30)
    else:
        frame_interval = 1.0
        max_video_frames = 30
    method = st.radio("Segmentation", ["Watershed", "Contours", "YOLOv8-seg"])
    if method == "YOLOv8-seg":
        yolo_weights = st.file_uploader("Trusted YOLOv8-seg weights (.pt)", type=["pt"], help="Use weights trained to recognize your particle types.")
        confidence = st.slider("Detection confidence", 0.05, 0.95, 0.25, 0.05)
        st.caption("A general COCO model may not recognize microscope particles. Use particle-trained weights.")
    else:
        yolo_weights = None
        confidence = 0.25
        threshold_mode = st.selectbox("Threshold", ["Otsu (automatic)", "Manual"])
        threshold = st.slider("Manual threshold", 0, 255, 120, disabled=threshold_mode != "Manual")
        dark_foreground = st.toggle("Particles are darker than the background", value=True)
        morphology_kernel_size = st.select_slider("Cleanup kernel size", options=[3, 5, 7], value=3)
        morphology_iterations = st.slider("Noise cleanup iterations", 0, 3, 1)
        if method == "Watershed":
            watershed_peak_ratio = st.slider(
                "Watershed split sensitivity",
                0.15,
                0.80,
                0.35,
                0.05,
                help="Lower values create more watershed seeds and may split touching particles more aggressively.",
            )
        else:
            watershed_peak_ratio = 0.35
    min_area = st.number_input("Minimum particle area (px²)", min_value=1, value=30, step=5)
    use_calibration = st.checkbox("Apply micron calibration", value=False)
    microns_per_pixel = st.number_input(
        "Microns per pixel",
        min_value=0.000001,
        value=0.4,
        step=0.1,
        disabled=not use_calibration,
        help="Set from your microscope calibration.",
    )
    scale = microns_per_pixel if use_calibration else 1.0
    unit = "µm" if use_calibration else "px"
    st.caption("Turn on calibration to show physical dimensions; otherwise the app reports pixels.")

if input_kind == "Image":
    uploaded = st.file_uploader(
        "Upload microscope or particle images",
        type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
        accept_multiple_files=True,
    )
else:
    uploaded = st.file_uploader("Upload a microscope or particle video", type=["mp4", "mov", "avi", "mkv", "webm"])
if (input_kind == "Image" and not uploaded) or (input_kind == "Video" and uploaded is None):
    target = "image" if input_kind == "Image" else "video"
    st.info(f"Upload a {target} to start. For best results, use clear particles with contrast against the background.")
    st.stop()

with st.spinner("Segmenting particles…"):
    try:
        if input_kind == "Video":
            if method == "YOLOv8-seg":
                if yolo_weights is None:
                    st.warning("Upload trusted YOLOv8-seg weights trained for your particles to use this mode.")
                    st.stop()
                model = load_yolo_model(yolo_weights.getvalue())
                analyze_frame = lambda frame: analyze_yolo_image(frame, model, confidence=confidence, min_area=float(min_area))
            else:
                threshold_value = None if threshold_mode.startswith("Otsu") else threshold
                analyze_frame = lambda frame: analyze_image(
                    frame,
                    method=method.lower(),
                    threshold=threshold_value,
                    dark_foreground=dark_foreground,
                    min_area=float(min_area),
                    morphology_kernel_size=morphology_kernel_size,
                    morphology_iterations=morphology_iterations,
                    watershed_peak_ratio=watershed_peak_ratio,
                )
            video_result = analyze_video_bytes(
                uploaded.getvalue(),
                analyze_frame,
                frame_interval_seconds=frame_interval,
                max_frames=max_video_frames,
                filename=uploaded.name,
            )
            particles = video_result.particles.copy()
            preview_frames = video_result.preview_frames
            frame_summary = video_result.frame_summary
            image_summary = pd.DataFrame()
            image_overlays = []
            detection_label = "Particle detections"
            threshold_note = f"confidence {confidence:.2f}" if method == "YOLOv8-seg" else f"threshold {threshold_value if threshold_value is not None else 'Otsu'}"
        else:
            named_images = []
            try:
                for image_file in uploaded:
                    image_rgb = np.asarray(Image.open(image_file).convert("RGB"))
                    named_images.append((image_file.name, image_rgb))
            except Exception as exc:
                st.error(f"Could not read an uploaded image: {exc}")
                st.stop()
            if method == "YOLOv8-seg":
                if yolo_weights is None:
                    st.warning("Upload trusted YOLOv8-seg weights trained for your particles to use this mode.")
                    st.stop()
                model = load_yolo_model(yolo_weights.getvalue())
                analyze_frame = lambda frame: analyze_yolo_image(frame, model, confidence=confidence, min_area=float(min_area))
                threshold_note = f"confidence {confidence:.2f}"
            else:
                threshold_value = None if threshold_mode.startswith("Otsu") else threshold
                analyze_frame = lambda frame: analyze_image(
                    frame,
                    method=method.lower(),
                    threshold=threshold_value,
                    dark_foreground=dark_foreground,
                    min_area=float(min_area),
                    morphology_kernel_size=morphology_kernel_size,
                    morphology_iterations=morphology_iterations,
                    watershed_peak_ratio=watershed_peak_ratio,
                )
                threshold_note = f"threshold {threshold_value if threshold_value is not None else 'Otsu'}"
            batch_result = analyze_image_batch(named_images, analyze_frame)
            particles = batch_result.particles.copy()
            image_summary = batch_result.image_summary
            image_overlays = batch_result.overlays
            preview_frames = []
            frame_summary = pd.DataFrame()
            detection_label = "Particle detections" if len(named_images) > 1 else "Particles"
    except ImportError:
        st.error("YOLO support is optional. Install it with: python -m pip install -r requirements-yolo.txt")
        st.stop()
    except Exception as exc:
        st.error(f"Could not run segmentation: {exc}")
        st.stop()

if particles.empty:
    st.warning("No particles matched these settings. Try another threshold or a lower minimum area.")
else:
    particles["area"] = particles["area_px2"] * scale**2
    particles["equivalent_diameter"] = particles["equivalent_diameter_px"] * scale
    particles["major_axis"] = particles["major_axis_px"] * scale
    particles["minor_axis"] = particles["minor_axis_px"] * scale
    particles["input_type"] = input_kind.lower()
    particles["segmentation_method"] = method.lower()
    particles["minimum_area_px2"] = float(min_area)
    particles["microns_per_pixel"] = microns_per_pixel if use_calibration else np.nan
    if input_kind == "Video":
        particles["source_video"] = uploaded.name
    if method == "YOLOv8-seg":
        particles["confidence_threshold"] = confidence
    else:
        particles["threshold_mode"] = "Otsu automatic" if threshold_mode.startswith("Otsu") else "Manual"
        particles["dark_foreground"] = dark_foreground
        particles["morphology_kernel_size"] = morphology_kernel_size
        particles["morphology_iterations"] = morphology_iterations
        if method == "Watershed":
            particles["watershed_peak_ratio"] = watershed_peak_ratio

count_col, d10_col, d50_col, d90_col, mean_col, area_col = st.columns(6)
count_col.metric(detection_label, f"{len(particles):,}")
d10_col.metric(f"D10 ({unit})", f"{particles['equivalent_diameter'].quantile(0.10):.2f}" if len(particles) else "—", help="10% of measured particle diameters are at or below this value.")
d50_col.metric(f"D50 ({unit})", f"{particles['equivalent_diameter'].quantile(0.50):.2f}" if len(particles) else "—", help="The median measured particle diameter.")
d90_col.metric(f"D90 ({unit})", f"{particles['equivalent_diameter'].quantile(0.90):.2f}" if len(particles) else "—", help="90% of measured particle diameters are at or below this value.")
mean_col.metric(f"Mean diameter ({unit})", f"{particles['equivalent_diameter'].mean():.2f}" if len(particles) else "—")
area_col.metric(f"Total area ({unit}²)", f"{particles['area'].sum():,.1f}" if len(particles) else "—")

left, right = st.columns([1.15, 1])
with left:
    st.subheader("Segmentation overlay")
    if input_kind == "Video":
        st.caption(f"Analyzed {video_result.processed_frame_count} sampled frames from {video_result.duration_seconds:.1f} seconds of video.")
        if not frame_summary.empty:
            frame_chart = px.line(
                frame_summary,
                x="time_seconds",
                y="particle_count",
                labels={"time_seconds": "Time (seconds)", "particle_count": "Detections"},
            )
            st.plotly_chart(frame_chart, use_container_width=True)
        preview_columns = st.columns(min(2, max(1, len(preview_frames))))
        for index, (timestamp, overlay_rgb) in enumerate(preview_frames):
            with preview_columns[index % len(preview_columns)]:
                st.image(overlay_rgb, caption=f"{timestamp:.2f} seconds", use_container_width=True)
        st.caption("Detections from different frames are counted separately; the app does not track unique particles across time.")
        if preview_frames:
            overlay_archive = io.BytesIO()
            with zipfile.ZipFile(overlay_archive, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
                for index, (timestamp, overlay_rgb) in enumerate(preview_frames, start=1):
                    encoded_ok, encoded_overlay = cv2.imencode(".png", cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))
                    if encoded_ok:
                        archive.writestr(f"frame_{index}_{timestamp:.2f}s.png", encoded_overlay.tobytes())
            if archive.namelist():
                st.download_button(
                    "Download preview overlays (ZIP)",
                    data=overlay_archive.getvalue(),
                    file_name="particle_video_overlays.zip",
                    mime="application/zip",
                )
    else:
        if len(image_summary) > 1:
            st.caption(f"Analyzed {len(image_summary)} images. Counts are grouped by source image in the chart and CSV.")
            image_chart = px.bar(
                image_summary,
                x="source_image",
                y="particle_count",
                labels={"source_image": "Image", "particle_count": "Particles"},
            )
            st.plotly_chart(image_chart, use_container_width=True)
        overlay_columns = st.columns(2)
        for index, (filename, overlay_rgb, _) in enumerate(image_overlays):
            with overlay_columns[index % len(overlay_columns)]:
                st.image(overlay_rgb, caption=filename, use_container_width=True)
                encoded_ok, encoded_overlay = cv2.imencode(".png", cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))
                if encoded_ok:
                    st.download_button(
                        "Download overlay PNG",
                        data=encoded_overlay.tobytes(),
                        file_name=f"{filename.rsplit('.', 1)[0]}_overlay.png",
                        mime="image/png",
                        key=f"overlay_download_{index}",
                    )
        image_summary_csv = image_summary.to_csv(index=False).encode("utf-8")
        st.download_button("Download image counts as CSV", data=image_summary_csv, file_name="image_particle_counts.csv", mime="text/csv")
    st.caption(f"{method} segmentation · {threshold_note} · minimum area {min_area} px²")
with right:
    st.subheader("Particle size distribution")
    if len(particles):
        fig = px.histogram(particles, x="equivalent_diameter", nbins=24, labels={"equivalent_diameter": f"Equivalent diameter ({unit})", "count": "Particles"}, opacity=0.85)
        fig.update_layout(margin=dict(l=10, r=10, t=20, b=10), showlegend=False, bargap=0.08)
        st.plotly_chart(fig, use_container_width=True)
        sizes = np.sort(particles["equivalent_diameter"].to_numpy())
        cumulative = np.arange(1, len(sizes) + 1) / len(sizes) * 100
        cdf = px.line(x=sizes, y=cumulative, labels={"x": f"Equivalent diameter ({unit})", "y": "Cumulative particles (%)"})
        cdf.update_layout(margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(cdf, use_container_width=True)
    else:
        st.write("Distribution appears when particles are detected.")

st.subheader("Particle measurements")
if len(particles):
    measurement_columns = ["particle_id", "area", "equivalent_diameter", "major_axis", "minor_axis", "aspect_ratio", "centroid_x_px", "centroid_y_px"]
    if input_kind == "Video":
        measurement_columns = ["frame_number", "time_seconds"] + measurement_columns
    else:
        measurement_columns = ["image_number", "source_image"] + measurement_columns
    display = particles[measurement_columns].rename(columns={
        "frame_number": "Frame", "time_seconds": "Time (seconds)", "image_number": "Image number", "source_image": "Source image",
        "particle_id": "Particle", "area": f"Area ({unit}²)", "equivalent_diameter": f"Eq. diameter ({unit})",
        "major_axis": f"Major axis ({unit})", "minor_axis": f"Minor axis ({unit})", "aspect_ratio": "Aspect ratio",
        "centroid_x_px": "Centroid X (px)", "centroid_y_px": "Centroid Y (px)",
    })
    st.dataframe(display.round(3), use_container_width=True, hide_index=True)
    report_unit = "um" if use_calibration else "px"
    export_table = particles.rename(columns={
        "area": f"reported_area_{report_unit}2",
        "equivalent_diameter": f"reported_equivalent_diameter_{report_unit}",
        "major_axis": f"reported_major_axis_{report_unit}",
        "minor_axis": f"reported_minor_axis_{report_unit}",
    })
    csv = export_table.to_csv(index=False).encode("utf-8")
    st.download_button("Download measurements as CSV", data=csv, file_name="particle_measurements.csv", mime="text/csv")
if input_kind == "Video" and not frame_summary.empty:
    frame_csv = frame_summary.to_csv(index=False).encode("utf-8")
    st.download_button("Download per-frame counts as CSV", data=frame_csv, file_name="video_frame_counts.csv", mime="text/csv")

with st.expander("How to interpret these measurements"):
    st.markdown("Equivalent diameter is the diameter of a circle with the same measured area. D10, D50, and D90 are number-based size percentiles; D50 is the median. Aspect ratio is major axis divided by minor axis. Watershed can separate touching particles, but results depend on image contrast and threshold settings. Calibrate microns per pixel against a stage micrometer before interpreting physical sizes.")
