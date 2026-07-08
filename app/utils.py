"""
Utility functions for loading trained models and making predictions.
"""

from pathlib import Path
import joblib
from tensorflow.keras.models import load_model

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"


class ModelManager:
    def __init__(self):
        self._cache = {}

    def load(self, disease):
        if disease in self._cache:
            return self._cache[disease]

        model_dir = MODELS_DIR / disease

        scaler = joblib.load(model_dir / "scaler.pkl")

        keras_path = model_dir / "model.keras"
        sklearn_path = model_dir / "model.pkl"

        if keras_path.exists():
            model = load_model(keras_path)
            model_type = "keras"
        elif sklearn_path.exists():
            model = joblib.load(sklearn_path)
            model_type = "sklearn"
        else:
            raise FileNotFoundError(f"No saved model found in {model_dir}")

        self._cache[disease] = {
            "model": model,
            "scaler": scaler,
            "type": model_type,
        }

        return self._cache[disease]


model_manager = ModelManager()


def _predict(disease, features):
    assets = model_manager.load(disease)

    scaler = assets["scaler"]
    model = assets["model"]

    scaled = scaler.transform([features])

    if assets["type"] == "keras":
        probability = float(model.predict(scaled, verbose=0)[0][0])
        prediction = int(probability >= 0.5)
    else:
        prediction = int(model.predict(scaled)[0])
        if hasattr(model, "predict_proba"):
            probability = float(model.predict_proba(scaled)[0][1])
        else:
            probability = float(prediction)

    return prediction, probability


def predict_diabetes(form_data):
    """Convert diabetes form data into the feature order expected by the model."""
    features = [
        float(form_data["Pregnancies"]),
        float(form_data["Glucose"]),
        float(form_data["BloodPressure"]),
        float(form_data["SkinThickness"]),
        float(form_data["Insulin"]),
        float(form_data["BMI"]),
        float(form_data["DiabetesPedigreeFunction"]),
        float(form_data["Age"]),
    ]
    return _predict("diabetes", features)



def predict_heart(form_data):
    raise NotImplementedError(
        "Heart prediction requires the same preprocessing pipeline (especially one-hot encoding) used during training. Save and reuse the preprocessing pipeline before enabling web predictions."
    )



def predict_kidney(form_data):
    raise NotImplementedError(
        "Kidney prediction requires the same preprocessing and categorical encoding used during training. Save and reuse the preprocessing pipeline before enabling web predictions."
    )


