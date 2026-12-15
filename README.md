# ParticleScope

ParticleScope analyzes microscope and optical images with OpenCV. It detects particles using contours or watershed segmentation, measures their size, and displays a particle size distribution.

## Features

- Upload an image and adjust threshold and minimum particle area.
- View a numbered segmentation overlay.
- Measure particle area, equivalent diameter, axes, aspect ratio, and centroid.
- View size distribution charts and download measurements as CSV.

## Run locally

Python 3.10 or newer is recommended.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

## Calibration

Set **Microns per pixel** to the known distance in microns divided by its measured pixel length. Leave it at `1` to work in pixels.

## Limitations

This version analyzes still images. Watershed may over-split or miss touching particles, so check the overlay and adjust the threshold. YOLOv8 and video analysis are not included yet.
