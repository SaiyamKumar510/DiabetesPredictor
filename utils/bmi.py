"""
utils/bmi.py
------------
Pure-Python BMI utilities for the Diabetes Prediction Web Application.

No machine learning is involved here — just arithmetic and simple
rule-based classification, kept separate from the ML prediction
pipeline in ``utils/predictor.py``.
"""

from __future__ import annotations


def calculate_bmi(height: float, weight: float) -> float:
    """Calculate Body Mass Index (BMI).

    Args:
        height: Height in centimeters (cm).
        weight: Weight in kilograms (kg).

    Returns:
        BMI rounded to 2 decimal places.

    Raises:
        ValueError: If height or weight is not a positive number.
    """
    if height is None or weight is None:
        raise ValueError("Height and weight are required.")

    try:
        height = float(height)
        weight = float(weight)
    except (TypeError, ValueError) as exc:
        raise ValueError("Height and weight must be numeric.") from exc

    if height <= 0 or weight <= 0:
        raise ValueError("Height and weight must be positive numbers.")

    height_m = height / 100  # convert cm -> meters
    bmi = weight / (height_m ** 2)
    return round(bmi, 2)


def get_bmi_category(bmi: float) -> str:
    """Classify a BMI value into a standard health category.

    Args:
        bmi: The BMI value to classify.

    Returns:
        One of: "Underweight", "Normal", "Overweight", "Obese".

    Raises:
        ValueError: If bmi is not a positive number.
    """
    if bmi is None or bmi <= 0:
        raise ValueError("BMI must be a positive number.")

    if bmi < 18.5:
        return "Underweight"
    if bmi < 25:
        return "Normal"
    if bmi < 30:
        return "Overweight"
    return "Obese"


def get_health_recommendation(category: str) -> str:
    """Return a plain-language health recommendation for a BMI category.

    Args:
        category: BMI category, typically the output of
            ``get_bmi_category``.

    Returns:
        A short, actionable health recommendation string. Falls back to
        a generic message if the category is unrecognized.
    """
    recommendations = {
        "Underweight": (
            "Your BMI is below the healthy range. Consider a nutrient-dense "
            "diet with adequate calories and protein, and speak with a "
            "dietitian to build a sustainable weight-gain plan."
        ),
        "Normal": (
            "Your BMI is within the healthy range. Maintain your current "
            "activity level and a balanced diet, and keep up with routine "
            "health check-ups."
        ),
        "Overweight": (
            "Your BMI is above the healthy range. Gradual lifestyle changes "
            "— regular exercise and portion-controlled meals — can help "
            "bring it down over time."
        ),
        "Obese": (
            "Your BMI indicates a significantly elevated health risk. "
            "Please consult a healthcare provider about a structured, "
            "supervised weight-management plan."
        ),
    }

    return recommendations.get(
        category,
        "Unable to generate a recommendation for this category. "
        "Please consult a healthcare provider.",
    )