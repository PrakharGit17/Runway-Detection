# Runway Detection & Segmentation (Image & Video)

A Flask web application for automated airport runway segmentation using a **U-Net** deep learning model built with **Keras 3** and **TensorFlow**. Supports both static images and video streams, outputting binary segmentation masks ($512 \times 512$).

## Features
- **Image Segmentation:** Upload an image to generate and preview its corresponding binary runway mask side by side.
- **Video Processing:** Upload a video file to run frame-by-frame runway segmentation and export a browser-compatible MP4 (`avc1`/H.264 with `mp4v` fallback).
- **Keras 3 & macOS Ready:** Loads `unet_300.keras` via `keras.saving.load_model(..., compile=False)` for fast inference, disables the Flask reloader to prevent double model loading, and runs on port `5001` to avoid conflicts with macOS AirPlay Receiver (port `5000`).

## Tech Stack
- **Backend:** Flask, Werkzeug
- **Deep Learning:** Keras 3.9.2, TensorFlow 2.18.0 (`unet_300.keras`)
- **Computer Vision & Numerics:** OpenCV (`opencv-python`), NumPy

## Repository Structure
```text
runway-detection/
├── app.py                  # Flask server & U-Net inference pipeline
├── lib.py                  # Quick utility script to print library versions
├── unet_300.keras          # Trained U-Net model weights (ensure present before running)
├── requirements.txt        # Pinned Python dependencies
├── templates/
│   └── home_v2.html        # Frontend upload & results template
└── static/
    └── processed/          # Auto-created directory for uploaded inputs and output masks
```

## Setup & Local Run

1. **Create and activate a virtual environment**
   ```bash
   python3 -m venv myenv
   source myenv/bin/activate
   ```

2. **Install dependencies**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Run the application**
   Make sure `unet_300.keras` is in the same directory as `app.py`, then start the server:
   ```bash
   python app.py
   ```

4. **Open in your browser**
   Navigate to `http://127.0.0.1:5001` and upload a runway image or video.

## Notes
- `unet_300.keras` is required at runtime; if the file is too large for standard Git commits, track it with **Git LFS** or host it via GitHub Releases.
- `static/processed/` stores generated outputs dynamically and is safe to exclude from version control via `.gitignore`.