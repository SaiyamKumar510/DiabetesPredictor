"""
utils/predictor.py
-------------------
Machine learning inference utilities for the Diabetes Prediction Web
Application.

Responsibilities:
    * Load the trained Random Forest model and feature scaler exactly
      once (module-level singletons).
    * Rebuild, from raw form input, the *exact* 18-column feature
      vector the model was trained on (see ``diabetespredictionmodel.py``,
      section "6. Feature Engineering & Data Pre-processing"):
        - 6 numeric columns as-is
        - one-hot encoded ``gender`` (drop_first -> baseline "Female")
        - one-hot encoded ``smoking_history`` (drop_first -> baseline "No Info")
        - an engineered ``age_group`` bucket, one-hot encoded
          (drop_first -> baseline "Child"), using the same bins used
          during training: [0, 18, 30, 45, 60, 75, 100]
    * Run inference and translate the raw output into a risk level
      and a plain-language recommendation for the frontend.

The trained artifacts are expected at:
    models/model.pkl
    models/scaler.pkl

The scaler was fit with ``feature_names_in_`` set, which is used here
as the single source of truth for column order -- so if the model is
ever retrained with a different feature set, this module will build
the vector in the right order automatically instead of silently
producing garbage predictions.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths & module-level singletons
# ---------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")

_model = None
_scaler = None
_feature_order: List[str] = []

# ---------------------------------------------------------------------------
# Encoding maps -- these MUST match the pd.get_dummies(..., drop_first=True)
# encoding used during training on the Kaggle "Diabetes Prediction Dataset".
# ---------------------------------------------------------------------------

# Baseline category ("Female") is implicit -- all flags 0.
GENDER_FLAGS: Dict[str, Dict[str, int]] = {
    "female": {},
    "male": {"gender_Male": 1},
    "other": {"gender_Other": 1},
}

# Baseline category ("No Info") is implicit -- all flags 0.
SMOKING_FLAGS: Dict[str, Dict[str, int]] = {
    "no_info": {},
    "never": {"smoking_history_never": 1},
    "former": {"smoking_history_former": 1},
    "current": {"smoking_history_current": 1},
    "not_current": {"smoking_history_not current": 1},
    "ever": {"smoking_history_ever": 1},
}

# Same bin edges as ``pd.cut(df['age'], bins=[0,18,30,45,60,75,100], ...)``
# used in the training notebook. Baseline category ("Child") is implicit.
AGE_BIN_EDGES = (0, 18, 30, 45, 60, 75, 100)
AGE_GROUP_LABELS = (
    "Child",
    "Young Adult",
    "Adult",
    "Middle Aged",
    "Senior",
    "Elderly",
)


def _age_group_flags(age: float) -> Dict[str, int]:
    """Reproduce ``pd.cut`` bucketing (right-inclusive) for a single age."""
    clamped_age = min(age, AGE_BIN_EDGES[-1])
    for i in range(1, len(AGE_BIN_EDGES)):
        if clamped_age <= AGE_BIN_EDGES[i]:
            label = AGE_GROUP_LABELS[i - 1]
            break
    else:
        label = AGE_GROUP_LABELS[-1]

    if label == "Child":
        return {}
    return {f"age_group_{label}": 1}


class PredictorError(Exception):
    """Raised when input validation or inference fails."""


# ---------------------------------------------------------------------------
# Model / scaler loading
# ---------------------------------------------------------------------------

def load_model() -> Tuple[Any, Any]:
    """Load the trained model and scaler once, caching them in memory.

    Returns:
        A tuple of ``(model, scaler)``.

    Raises:
        PredictorError: If either artifact cannot be found or loaded.
    """
    global _model, _scaler, _feature_order

    if _model is not None and _scaler is not None:
        return _model, _scaler

    try:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file not found at: {MODEL_PATH}")
        if not os.path.exists(SCALER_PATH):
            raise FileNotFoundError(f"Scaler file not found at: {SCALER_PATH}")

        _model = joblib.load(MODEL_PATH)
        _scaler = joblib.load(SCALER_PATH)

        feature_names = getattr(_scaler, "feature_names_in_", None)
        if feature_names is not None:
            _feature_order = list(feature_names)
        else:
            # Fallback: the exact training column order if the scaler
            # wasn't fit on a DataFrame (older scikit-learn versions).
            _feature_order = [
                "age", "hypertension", "heart_disease", "bmi",
                "HbA1c_level", "blood_glucose_level",
                "gender_Male", "gender_Other",
                "smoking_history_current", "smoking_history_ever",
                "smoking_history_former", "smoking_history_never",
                "smoking_history_not current",
                "age_group_Young Adult", "age_group_Adult",
                "age_group_Middle Aged", "age_group_Senior",
                "age_group_Elderly",
            ]
    except Exception as exc:  # noqa: BLE001 - surfaced as a clean error upstream
        raise PredictorError(f"Failed to load model/scaler: {exc}") from exc

    return _model, _scaler


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def preprocess_input(form_data: Dict[str, Any]) -> np.ndarray:
    """Convert raw form input into a scaled feature vector.

    Args:
        form_data: Dictionary containing the raw request values with
            keys: ``gender``, ``age``, ``hypertension``, ``heart_disease``,
            ``smoking_history``, ``bmi``, ``HbA1c_level``,
            ``blood_glucose_level``.

    Returns:
        A 2D NumPy array of shape ``(1, n_features)``, scaled and ready
        for the model.

    Raises:
        PredictorError: If a required field is missing or invalid.
    """
    _, scaler = load_model()

    try:
        gender_raw = str(form_data.get("gender", "")).strip().lower()
        smoking_raw = str(form_data.get("smoking_history", "")).strip().lower()

        if gender_raw not in GENDER_FLAGS:
            raise ValueError(f"Invalid gender value: '{gender_raw}'")
        if smoking_raw not in SMOKING_FLAGS:
            raise ValueError(f"Invalid smoking history value: '{smoking_raw}'")

        age = float(form_data.get("age"))
        hypertension = int(form_data.get("hypertension"))
        heart_disease = int(form_data.get("heart_disease"))
        bmi = float(form_data.get("bmi"))
        hba1c_level = float(form_data.get("HbA1c_level"))
        blood_glucose_level = float(form_data.get("blood_glucose_level"))

        if hypertension not in (0, 1):
            raise ValueError("Hypertension must be 0 or 1.")
        if heart_disease not in (0, 1):
            raise ValueError("Heart disease must be 0 or 1.")
        if not (0 < age <= 120):
            raise ValueError("Age must be between 1 and 120.")
        if not (10 <= bmi <= 70):
            raise ValueError("BMI must be between 10 and 70.")
        if not (3 <= hba1c_level <= 20):
            raise ValueError("HbA1c level must be between 3 and 20.")
        if not (50 <= blood_glucose_level <= 400):
            raise ValueError("Blood glucose level must be between 50 and 400.")

    except (TypeError, ValueError) as exc:
        raise PredictorError(f"Invalid input data: {exc}") from exc

    # Base numeric feature values.
    row: Dict[str, float] = {
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "bmi": bmi,
        "HbA1c_level": hba1c_level,
        "blood_glucose_level": blood_glucose_level,
    }

    # One-hot flags (drop_first encoding, exactly as during training).
    row.update(GENDER_FLAGS[gender_raw])
    row.update(SMOKING_FLAGS[smoking_raw])
    row.update(_age_group_flags(age))

    # Assemble the vector in the scaler's exact expected column order,
    # defaulting any dummy column not set above to 0.
    ordered_values = [row.get(col, 0) for col in _feature_order]
    features = np.array([ordered_values], dtype=float)

    try:
        scaled_features = scaler.transform(pd.DataFrame(features, columns=_feature_order))
    except Exception as exc:  # noqa: BLE001
        raise PredictorError(f"Failed to scale input features: {exc}") from exc

    return scaled_features


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def predict_diabetes(form_data: Dict[str, Any]) -> Dict[str, Any]:
    """Run the full inference pipeline for a single patient record.

    Args:
        form_data: Raw request values (see ``preprocess_input``).

    Returns:
        A dictionary with keys:
            ``prediction`` (int: 0 or 1),
            ``prediction_label`` (str),
            ``probability`` (float, percentage 0-100),
            ``risk_level`` (str),
            ``recommendation`` (str).

    Raises:
        PredictorError: If preprocessing or inference fails.
    """
    model, _ = load_model()
    scaled_features = preprocess_input(form_data)

    try:
        prediction = int(model.predict(scaled_features)[0])

        probability = 0.0
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(scaled_features)[0]
            # Probability of the positive ("diabetic") class.
            positive_index = 1 if len(proba) > 1 else 0
            probability = round(float(proba[positive_index]) * 100, 2)
        else:
            # Fallback when the model has no predict_proba method.
            probability = 100.0 if prediction == 1 else 0.0

    except Exception as exc:  # noqa: BLE001
        raise PredictorError(f"Model inference failed: {exc}") from exc

    risk_level = get_risk_level(probability)
    recommendation = get_health_recommendation(risk_level)

    return {
        "prediction": prediction,
        "prediction_label": "Diabetic" if prediction == 1 else "Non-Diabetic",
        "probability": probability,
        "risk_level": risk_level,
        "recommendation": recommendation,
    }


# ---------------------------------------------------------------------------
# Risk level & recommendations
# ---------------------------------------------------------------------------

def get_risk_level(probability: float) -> str:
    """Map a predicted probability to a human-readable risk level.

    Args:
        probability: Probability of the positive class, as a
            percentage (0-100).

    Returns:
        One of: "Low", "Moderate", "High".
    """
    if probability < 30:
        return "Low"
    if probability < 65:
        return "Moderate"
    return "High"


def get_health_recommendation(risk_level: str) -> str:
    """Return a plain-language recommendation for a given risk level.

    Args:
        risk_level: Output of ``get_risk_level``.

    Returns:
        A short, actionable recommendation string.
    """
    recommendations: Dict[str, str] = {
        "Low": (
            "Your indicators are within a healthy range. Maintain regular "
            "physical activity, a balanced diet, and annual health "
            "check-ups."
        ),
        "Moderate": (
            "A few markers are trending upward. Consider a follow-up "
            "HbA1c test and a consultation with your physician within "
            "the next few months."
        ),
        "High": (
            "Multiple markers suggest elevated risk. Please schedule a "
            "clinical evaluation soon and discuss a personalized "
            "management plan with a healthcare provider."
        ),
    }

    return recommendations.get(
        risk_level,
        "Unable to generate a recommendation. Please consult a "
        "healthcare provider.",
    )
