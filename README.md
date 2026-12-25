# Runway Detection

A Flask + Keras 3 web application for runway segmentation in **images** and **videos** using a trained U-Net model (`unet_300.keras`). Configured for macOS and local browser playback.

## Features
- **Image segmentation:** Upload a runway image and view the original alongside the predicted binary mask (`512×512`).
- **Video segmentation:** Upload a video to generate a frame-by-frame predicted mask video (`avc1`/H.264 with `mp4v` fallback).
- **macOS-friendly setup:** Runs on port `5001` (avoiding macOS AirPlay Receiver on port `5000`) with `use_reloader=False` so the model is loaded only once.

## Tech Stack
- **Backend:** Flask 3.1.0, Werkzeug 3.1.3
- **Deep Learning:** Keras 3.9.2, TensorFlow 2.18.0
- **Computer Vision / Data:** OpenCV (`opencv-python` 4.11.0.86), NumPy 1.26.4

## Project Structure
```text
Runway-Detection/
├── app.py
├── lib.py
├── requirements.txt
├── setup_and_run.sh
├── unet_300.keras          # Model weights (place in root directory)
└── templates/
    └── home_v2.html
