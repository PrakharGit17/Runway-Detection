# Runway Detection - merged v1 (image) + v2 (video), fixed for macOS + Keras 3
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from flask import Flask, render_template, request
import numpy as np
import cv2
import keras                      # Keras 3 (model was saved with it); NOT tf_keras
from werkzeug.utils import secure_filename

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "processed")
MODEL_PATH = os.path.join(BASE_DIR, "unet_300.keras")
IMAGE_SIZE = 512

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

model = keras.saving.load_model(MODEL_PATH, compile=False)  # compile not needed for inference


def predict_rgb(rgb_image):
    """rgb_image: HxWx3 uint8 RGB -> 512x512 uint8 mask (0/255)."""
    rgb_image = cv2.resize(rgb_image, (IMAGE_SIZE, IMAGE_SIZE))
    batch = np.expand_dims(rgb_image, axis=0)
    pred = model.predict(batch, verbose=0)[0].squeeze()
    return (pred > 0.5).astype(np.uint8) * 255


def predict_image(image_path, output_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Could not read image")
    mask = predict_rgb(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    cv2.imwrite(output_path, mask)


def open_writer(path, fps):
    # avc1 (H.264) plays in browsers; fall back to mp4v if unavailable
    for codec in ("avc1", "mp4v"):
        w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec), fps, (IMAGE_SIZE, IMAGE_SIZE))
        if w.isOpened():
            return w
    raise RuntimeError("Could not open video writer")


def process_video(video_path, output_path):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    out = open_writer(output_path, fps)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        mask = predict_rgb(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        out.write(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))
    cap.release()
    out.release()


@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        f = request.files.get("image")
        if f and f.filename:
            name = secure_filename(f.filename)
            input_path = os.path.join(UPLOAD_FOLDER, "input_" + name)
            f.save(input_path)

            if "video" in (f.content_type or ""):
                out_name = "output_" + os.path.splitext(name)[0] + ".mp4"
                process_video(input_path, os.path.join(UPLOAD_FOLDER, out_name))
                return render_template("home_v2.html",
                                       processed_video="processed/" + out_name,
                                       is_video=True)

            predict_image(input_path, os.path.join(UPLOAD_FOLDER, "mask_" + name))
            return render_template("home_v2.html",
                                   processed_image="processed/input_" + name,
                                   predicted_mask="processed/mask_" + name,
                                   is_video=False)
    return render_template("home_v2.html")


if __name__ == "__main__":
    # Port 5001: macOS AirPlay Receiver already uses 5000.
    # use_reloader=False so the model isn't loaded twice.
    app.run(host="127.0.0.1", port=5001, debug=True, use_reloader=False)
