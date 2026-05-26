# 🍇 Grape Disease & Crop Recommendation System

A dual-purpose AI-powered web application that combines **grape disease detection** from leaf images with **crop recommendation** based on soil and climate conditions.

---

## Description

This project addresses two agricultural challenges in a single Flask application:

1. **Grape Disease Detection** — Upload a photo of a grape leaf and the app classifies it into one of four categories: *Black Rot*, *ESCA*, *Healthy*, or *Leaf Blight*. The model is a fine-tuned **Xception** deep learning network trained to 99.94% accuracy. A confidence threshold guards against non-grape inputs.

2. **Crop Recommendation** — Enter soil nutrient levels (N, P, K), temperature, humidity, pH, and rainfall, and the app recommends the most suitable crop to grow. This is powered by a **Random Forest** classifier that achieved 99.55% test accuracy across 22 crop types, benchmarked against Gradient Boosting, SVM, Decision Tree, KNN, and Logistic Regression.

---

## Project Structure

```
grape_disease/
├── app.py                        # Flask application (routes & model inference)
├── train_model.py                # Crop recommendation model training script
├── models/
│   ├── xception-Grape Disease-99.94.h5   # Grape disease deep learning model
│   ├── crop_rf_model.pkl                 # Trained Random Forest crop model
│   └── label_encoder.pkl                 # Label encoder for crop classes
├── templates/
│   └── index.html                # Frontend UI
├── static/
│   └── style.css                 # Stylesheet
├── tests/
│   ├── train_all.py              # Benchmark training script (all models)
│   ├── Crop_recommendation.csv   # Dataset used for crop model training
│   ├── models/
│   │   ├── crop_rf_model.pkl
│   │   ├── label_encoder.pkl
│   │   └── benchmark_results.json
│   └── plots/
│       ├── metrics_comparison.png
│       ├── label_distribution.png
│       ├── feature_importance.png
│       └── model_benchmark.png
└── modelgrape.ipynb              # Jupyter notebook for grape model training
```

---

## Models & Performance

### Grape Disease Detection (Xception CNN)
| Metric | Value |
|---|---|
| Architecture | Xception (transfer learning) |
| Input size | 224 × 224 RGB |
| Classes | Black Rot, ESCA, Healthy, Leaf Blight |
| Test Accuracy | **99.94%** |
| Confidence threshold | 70% (rejects non-grape images) |

### Crop Recommendation (Random Forest)
| Model | Test Acc | CV Mean | F1 |
|---|---|---|---|
| **Random Forest** ✅ | **99.55%** | 99.45% | 99.55% |
| SVM | 98.41% | 98.27% | 98.40% |
| Gradient Boosting | 98.86% | 99.09% | 98.87% |
| Decision Tree | 97.95% | 98.68% | 97.94% |
| KNN | 97.73% | 97.95% | 97.72% |
| Logistic Regression | 97.27% | 97.14% | 97.25% |

Input features: `N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`

---

## Installation

### Prerequisites
- Python 3.8+
- pip

### Steps

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd grape_disease

# 2. Install dependencies
pip install flask tensorflow pillow numpy scikit-learn pandas

# 3. Ensure model files are in place
#    models/xception-Grape Disease-99.94.h5
#    models/crop_rf_model.pkl
#    models/label_encoder.pkl

# 4. Run the app
python app.py
```

The app will be available at `http://127.0.0.1:5000`.

---

## Usage

### Grape Disease Detection
1. Open the app in your browser.
2. Upload a clear photo of a grape leaf.
3. The app returns the predicted condition, confidence score, and top-3 predictions.
4. If the image is not recognized as a grape leaf (confidence < 70%), a warning is shown.

### Crop Recommendation
1. Fill in soil and climate parameters: N, P, K, temperature, humidity, pH, rainfall.
2. Submit the form.
3. The app returns the recommended crop for the given conditions.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Renders the main UI |
| `POST` | `/predict` | Crop recommendation — form fields: `N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall` |
| `POST` | `/predict_grape` | Grape disease detection — multipart form field: `image` (JPEG/PNG) |

### Example response — `/predict_grape`
```json
{
  "valid": true,
  "plant": "Grape",
  "condition": "Black Rot",
  "is_healthy": false,
  "confidence": 97.3,
  "top3": [
    { "label": "Black Rot",    "confidence": 97.3 },
    { "label": "Leaf Blight",  "confidence": 2.1  },
    { "label": "ESCA",         "confidence": 0.4  }
  ]
}
```

---

## Retraining

### Crop model
```bash
python train_model.py
```
Expects `Crop_recommendation.csv` in the working directory. Saves the model and encoder to `models/`.

### Grape disease model
Open and run `modelgrape.ipynb` in Jupyter. The notebook covers data loading, augmentation, Xception fine-tuning, and evaluation.

---

## Tech Stack

- **Backend:** Python, Flask
- **Deep Learning:** TensorFlow / Keras (Xception)
- **Machine Learning:** scikit-learn (Random Forest)
- **Data:** NumPy, Pandas, Pillow

---

## License

This project is for educational and research purposes.
