# ParticleScope — Real-Time CV Object & Particle Size Analyzer

A beginner-friendly computer vision project for counting and measuring particles in microscope or optical images. This starter milestone uses OpenCV thresholding, contours, and watershed segmentation, then presents measurements and particle size distributions in a Streamlit dashboard.

## Current features

- Upload PNG, JPEG, BMP, or TIFF images
- Choose contour or watershed segmentation
- Use automatic Otsu or manual grayscale thresholding
- Filter detections by minimum area
- Inspect a numbered segmentation overlay
- Measure area, equivalent diameter, major/minor axes, aspect ratio, and centroid
- Calibrate pixel measurements to microns
- View a size histogram and cumulative particle curve
- Download a CSV report

## Run locally

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Activate the environment:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies and start the dashboard:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Calibration

Measure a known distance in pixels using a stage micrometer, then set `Microns per pixel` to:

```text
known distance in microns / measured distance in pixels
```

For example, a 100 µm scale covering 250 pixels gives 0.4 µm/pixel. Without calibration, leave the value at 1 to read dimensions in pixels.

## Segmentation notes

The app assumes a reasonably even background and particles with contrast from that background. Choose whether foreground particles are darker or lighter. Watershed uses distance-transform peaks to split touching regions; it can over-split or under-split noisy objects. Review the overlay and tune threshold/minimum area before exporting measurements. Measurements are 2D estimates and do not describe particle depth or volume.

## Four-week learning roadmap

1. **Week 1 — OpenCV foundations:** grayscale, thresholding, morphology, contours, and bounding/area measurements.
2. **Week 2 — Instance segmentation:** compare watershed with a pretrained YOLOv8-seg model and evaluate overlapping particles.
3. **Week 3 — Dashboard:** expand image analysis to sampled video frames and refine interactive PSD reporting.
4. **Week 4 — Polish and demo:** evaluate 5–10 varied images, document limitations, deploy on Streamlit Community Cloud, and record a short demo.

## Planned improvements

- Optional YOLOv8-seg inference for trained microscopy weights
- Video/webcam analysis with configurable frame sampling
- Sample image gallery and repeatable evaluation set
- Distribution summaries and exportable annotated images

## Project layout

```text
app.py                         Streamlit user interface
particle_analyzer/pipeline.py OpenCV segmentation and measurements
requirements.txt              Python dependencies
```

## Learning resources

- [OpenCV watershed tutorial](https://docs.opencv.org/4.x/d3/db4/tutorial_py_watershed.html)
- [Ultralytics segmentation task](https://docs.ultralytics.com/tasks/segment/)
- [Streamlit documentation](https://docs.streamlit.io/)
- [Plotly histograms](https://plotly.com/python/histograms/)
- [Roboflow Universe](https://universe.roboflow.com/)
