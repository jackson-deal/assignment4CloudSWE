import base64
import io
import os

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image

IMAGE_SIZE = 256
MAX_BYTES = 6 * 1024 * 1024
ALLOWED_FORMATS = ["JPEG", "PNG", "BMP", "WEBP"]

Image.MAX_IMAGE_PIXELS = 40000000

application = Flask(__name__, static_folder="static", static_url_path="")
application.config["MAX_CONTENT_LENGTH"] = MAX_BYTES

folder = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(folder, "cats_dogs_model.tflite")

interpreter = None
input_details = None
output_details = None

if os.path.exists(model_path):
    interpreter = Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()


def get_image_bytes():
    if "image" in request.files:
        uploaded = request.files["image"]

        if uploaded.filename == "":
            return None, "No file was selected."

        return uploaded.read(), None

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return None, "Send a file called image, or JSON with image_base64."

    text = data.get("image_base64")

    if not isinstance(text, str) or text.strip() == "":
        return None, "Send a file called image, or JSON with image_base64."

    if text.startswith("data:") and "," in text:
        text = text.split(",", 1)[1]

    if len(text) > MAX_BYTES * 2:
        return None, "That image is too large."

    try:
        return base64.b64decode(text, validate=True), None
    except Exception:
        return None, "The base64 text could not be decoded."


def open_image(raw):
    try:
        check = Image.open(io.BytesIO(raw))
        check.verify()
    except Exception:
        return None, "That file is not a readable image."

    if check.format not in ALLOWED_FORMATS:
        return None, "Image must be a JPEG, PNG, BMP or WEBP file."

    try:
        picture = Image.open(io.BytesIO(raw))
        picture = picture.convert("RGB")
    except Exception:
        return None, "That image could not be opened."

    if picture.width < 16 or picture.height < 16:
        return None, "That image is too small to classify."

    return picture.resize((IMAGE_SIZE, IMAGE_SIZE)), None


@application.route("/")
def home():
    return send_from_directory(application.static_folder, "index.html")


@application.route("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": interpreter is not None})


@application.route("/predict", methods=["POST"])
def predict():
    if interpreter is None:
        return jsonify({"error": "The model file is missing on the server."}), 503

    raw, problem = get_image_bytes()

    if problem is not None:
        return jsonify({"error": problem}), 400

    if raw is None or len(raw) == 0:
        return jsonify({"error": "The uploaded file is empty."}), 400

    if len(raw) > MAX_BYTES:
        return jsonify({"error": "That image is larger than 6 MB."}), 413

    picture, problem = open_image(raw)

    if problem is not None:
        return jsonify({"error": problem}), 400

    pixels = np.asarray(picture, dtype=np.float32) / 255.0
    pixels = np.expand_dims(pixels, axis=0)

    try:
        interpreter.set_tensor(input_details[0]["index"], pixels)
        interpreter.invoke()
        score = float(interpreter.get_tensor(output_details[0]["index"])[0][0])
    except Exception:
        return jsonify({"error": "The model could not classify that image."}), 500

    if score > 0.5:
        label = "dog"
        confidence = score
    else:
        label = "cat"
        confidence = 1.0 - score

    return jsonify({
        "label": label,
        "confidence": round(confidence * 100, 1),
        "score": round(score, 4)
    })


@application.errorhandler(413)
def file_too_big(error):
    return jsonify({"error": "That image is larger than 6 MB."}), 413


if __name__ == "__main__":
    application.run(host="0.0.0.0", port=5000)
