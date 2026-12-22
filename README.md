# ParticleScope

ParticleScope analyzes microscope and optical images with OpenCV. It detects particles using contours or watershed segmentation, measures their size, and displays a particle size distribution.

## Features

- Upload one or several images and adjust threshold and minimum particle area.
- Upload a video and sample frames at a chosen interval.
- Choose contours, watershed, or YOLOv8-seg with particle-trained weights.
- Tune thresholding, noise cleanup, and watershed splitting.
- View a numbered segmentation overlay.
- Download the overlay as a PNG image.
- Measure particle area, equivalent diameter, axes, aspect ratio, and centroid.
- Summarize sizes with D10, D50, and D90 percentiles.
- View size distribution charts and download measurements as CSV.
- Compare particle counts across uploaded images.
- CSV reports retain raw pixel values and label calibrated result columns with their units.
- Measurement exports include the source image/frame and the settings used for each result.
- View detections per sampled video frame and download frame counts.
- Download the sampled video preview overlays together as a ZIP file.

## Run locally

Python 3.10 or newer is recommended.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and sign in with GitHub.
3. Create an app and select this repository, the `main` branch, and `app.py` as the entry point.
4. Deploy the app. Community Cloud installs the packages listed in `requirements.txt`.

The standard deployment supports the OpenCV contour and watershed methods. YOLOv8 is optional and needs compatible particle-trained weights; the weights file is not included in this repository. To use YOLO in a cloud deployment, configure the deployment to install the packages in `requirements-yolo.txt` and provide the model weights through a suitable private or hosted storage setup.

The app's visual theme is set in `.streamlit/config.toml` and applies locally and in Community Cloud.

YOLOv8 support is optional. Install it when you want to use a trusted segmentation model:

```powershell
python -m pip install -r requirements-yolo.txt
```

## Calibration

Set **Microns per pixel** to the known distance in microns divided by its measured pixel length. Leave it at `1` to work in pixels.

## Limitations

Watershed may over-split or miss touching particles, so check the overlay and adjust the threshold. YOLOv8 needs weights trained for the particles you want to measure; generic weights may not detect microscope samples. Video detections are counted per sampled frame; particles are not tracked between frames. Some video codecs may not open in OpenCV; H.264 MP4 is recommended.
