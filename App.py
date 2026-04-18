import os
import io
import numpy as np
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from PIL import Image
import tensorflow as tf

app = Flask(__name__)
CORS(app)

# ── Load model once at startup ──────────────────────────────────────────────
# Use abspath so the path is correct regardless of where Flask is launched from
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best_model.keras")
model = None

def load_model():
    global model
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at: {MODEL_PATH}\n"
            "Make sure 'best_model.keras' is in the same folder as App.py"
        )
    print(f"Loading MediScan model from: {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ Model loaded successfully!")

def preprocess_image(image_bytes):
    """Convert uploaded image bytes → model-ready numpy array."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((224, 224))
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)   # shape: (1, 224, 224, 3)
    return arr

# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Guard: always return JSON — never let Flask return an HTML error page
    if model is None:
        return jsonify({"error": "Model is not loaded. Check server logs."}), 503

    if "image" not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    allowed = {"jpg", "jpeg", "png", "bmp", "tiff", "webp"}
    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in allowed:
        return jsonify({"error": f"Unsupported file type: .{ext}"}), 400

    try:
        image_bytes = file.read()
        arr = preprocess_image(image_bytes)
        prediction = model.predict(arr, verbose=0)[0][0]   # scalar 0-1

        # Model output: >0.5 = Normal, <=0.5 = Diabetic Retinopathy
        if prediction > 0.5:
            label      = "Normal"
            confidence = float(prediction)
            risk       = "low"
        else:
            label      = "Diabetic Retinopathy"
            confidence = float(1 - prediction)
            risk       = "high"

        return jsonify({
            "result":     label,
            "confidence": round(confidence * 100, 2),
            "risk":       risk,
            "raw_score":  round(float(prediction), 4)
        })

    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None})

# ── Global error handlers — always return JSON, never HTML ───────────────────
@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Route not found"}), 404

@app.errorhandler(500)
def server_error(e):
    return jsonify({"error": "Internal server error"}), 500

# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    load_model()
    app.run(debug=True, host="0.0.0.0", port=5000)