# app.py
from flask import Flask, render_template, request, jsonify
import numpy as np
import pickle
import os
import io

app = Flask(__name__)

# ── Crop Recommendation Model ──────────────────────────────────────────────
MODEL_PATH   = os.path.join('models', 'crop_rf_model.pkl')
ENCODER_PATH = os.path.join('models', 'label_encoder.pkl')
model = label_encoder = None

try:
    with open(MODEL_PATH,   'rb') as f: model         = pickle.load(f)
    with open(ENCODER_PATH, 'rb') as f: label_encoder = pickle.load(f)
    print("✅ Crop model loaded.")
except FileNotFoundError as e:
    print(f"❌ Crop model missing: {e}")

FEATURES = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']

# ── Grape Disease Classes ──────────────────────────────────────────────────
GRAPE_CLASSES  = ['Black Rot', 'ESCA', 'Healthy', 'Leaf Blight']
GRAPE_IMG_SIZE = 224
CONFIDENCE_THRESHOLD = 70.0   # below this → not a grape leaf

# ── Model globals ──────────────────────────────────────────────────────────
grape_model = None

def load_models():
    global grape_model

    # Grape Disease Xception
    grape_path = os.path.join('models', 'xception-Grape Disease-99.94.h5')
    if os.path.exists(grape_path):
        try:
            import tensorflow as tf
            grape_model = tf.keras.models.load_model(grape_path)
            print(f"✅ Grape disease model loaded. Classes: {GRAPE_CLASSES}")
        except Exception as e:
            print(f"❌ Grape disease model error: {e}")
    else:
        print("⚠️  Grape disease model not found — place xception-Grape Disease-99.94.h5 in /models/")

load_models()

# ── Image helpers ──────────────────────────────────────────────────────────
def decode_image(image_bytes):
    from PIL import Image
    return Image.open(io.BytesIO(image_bytes)).convert('RGB')

def preprocess_for_grape(pil_img):
    pil_img = pil_img.resize((GRAPE_IMG_SIZE, GRAPE_IMG_SIZE))
    arr = np.array(pil_img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)

# ── Routes ─────────────────────────────────────────────────────────────────
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or label_encoder is None:
        return jsonify({'error': 'Crop model not loaded.'}), 500
    try:
        data = [float(request.form.get(f, 0)) for f in FEATURES]
        crop = label_encoder.inverse_transform(model.predict(np.array([data])))[0]
        return jsonify({'crop': crop})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/predict_grape', methods=['POST'])
def predict_grape():
    if grape_model is None:
        return jsonify({'error': 'Grape disease model not loaded.',
                        'hint':  'Place xception-Grape Disease-99.94.h5 in /models/'}), 503

    if 'image' not in request.files or not request.files['image'].filename:
        return jsonify({'error': 'No image provided.'}), 400

    try:
        pil_img = decode_image(request.files['image'].read())
    except Exception as e:
        return jsonify({'error': f'Cannot read image: {e}'}), 400

    arr        = preprocess_for_grape(pil_img)
    preds      = grape_model.predict(arr, verbose=0)[0]
    confidence = float(np.max(preds)) * 100

    # ── Low-confidence guard: likely not a grape leaf ──────────────────
    if confidence < CONFIDENCE_THRESHOLD:
        return jsonify({
            'valid':   False,
            'message': 'This does not look like a grape leaf. Please try a clearer photo of a grape leaf.'
        })

    class_idx  = int(np.argmax(preds))
    predicted  = GRAPE_CLASSES[class_idx]
    is_healthy = predicted.lower() == 'healthy'

    top_indices = np.argsort(preds)[::-1]
    top3 = [
        {'label': GRAPE_CLASSES[i], 'confidence': round(float(preds[i]) * 100, 1)}
        for i in top_indices[:3]
    ]

    return jsonify({
        'valid':      True,
        'plant':      'Grape',
        'condition':  predicted,
        'is_healthy': is_healthy,
        'confidence': round(confidence, 1),
        'top3':       top3
    })

if __name__ == '__main__':
    app.run(debug=True)