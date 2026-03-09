"""
Utility functions for Student Performance Prediction System.
Modular, reusable helpers for the Streamlit app and model pipeline.
"""

import pandas as pd
import numpy as np


def get_performance_category(score):
    """
    Convert predicted score to performance category.
    Poor: 0-40, Average: 41-60, Good: 61-80, Excellent: 81-100
    """
    if score <= 40:
        return "Poor"
    elif score <= 60:
        return "Average"
    elif score <= 80:
        return "Good"
    else:
        return "Excellent"


def get_performance_emoji(category):
    """Return emoji for performance category (Gen Z style)."""
    emojis = {
        "Poor": "😓",
        "Average": "😐",
        "Good": "😊",
        "Excellent": "🔥"
    }
    return emojis.get(category, "📊")


def get_confidence_range(r2_score, predicted_score):
    """
    Calculate prediction confidence range based on model R².
    Higher R² = tighter range (more confident)
    """
    # Approximate uncertainty: when R² is 0.9, range is ±3; when 0.5, range is ±8
    uncertainty = 15 * (1 - r2_score)  # Rough heuristic
    lower = max(0, predicted_score - uncertainty)
    upper = min(100, predicted_score + uncertainty)
    return lower, upper


def get_analytics_summary(df):
    """
    Compute analytics dashboard stats: average, min, max for final_exam_score
    Returns dict with stats
    """
    scores = df['final_exam_score']
    return {
        'average': round(scores.mean(), 1),
        'min': round(scores.min(), 1),
        'max': round(scores.max(), 1),
        'median': round(scores.median(), 1),
        'std': round(scores.std(), 1),
        'count': len(scores)
    }


def prepare_prediction_csv(predictions_data):
    """
    Convert prediction results to downloadable CSV format.
    predictions_data: list of dicts with prediction details
    """
    return pd.DataFrame(predictions_data)


def run_prediction(model_pkg, study_hours, attendance, previous_score, assignment_rate,
                   internet_access, parental_edu, extra_coaching, sleep_hours, social_media):
    """
    Run a single prediction using the trained model.
    Returns: (predicted_score, category, lower, upper) or None on error.
    """
    import numpy as np
    try:
        encoders = model_pkg['encoders']
        internet_enc = encoders['internet_access'].transform([internet_access])[0]
        parental_enc = encoders['parental_education_level'].transform([parental_edu])[0]
        coaching_enc = encoders['extra_coaching_classes'].transform([extra_coaching])[0]
        X = np.array([[
            study_hours, attendance, previous_score, assignment_rate,
            internet_enc, parental_enc, coaching_enc, sleep_hours, social_media
        ]])
        X_scaled = model_pkg['scaler'].transform(X)
        pred = model_pkg['model'].predict(X_scaled)[0]
        pred = max(0, min(100, float(pred)))
        category = get_performance_category(pred)
        r2 = model_pkg['r2_score']
        lower, upper = get_confidence_range(r2, pred)
        return pred, category, lower, upper
    except Exception:
        return None


def validate_inputs(input_dict):
    """
    Basic validation for user inputs.
    Returns: (is_valid, error_message)
    """
    try:
        if input_dict['study_hours_per_day'] < 0 or input_dict['study_hours_per_day'] > 24:
            return False, "Study hours must be between 0 and 24"
        if input_dict['attendance_percentage'] < 0 or input_dict['attendance_percentage'] > 100:
            return False, "Attendance must be between 0 and 100"
        if input_dict['previous_exam_score'] < 0 or input_dict['previous_exam_score'] > 100:
            return False, "Previous exam score must be between 0 and 100"
        if input_dict['assignment_completion_rate'] < 0 or input_dict['assignment_completion_rate'] > 100:
            return False, "Assignment completion rate must be between 0 and 100"
        if input_dict['sleep_hours'] < 0 or input_dict['sleep_hours'] > 24:
            return False, "Sleep hours must be between 0 and 24"
        if input_dict['social_media_hours'] < 0 or input_dict['social_media_hours'] > 24:
            return False, "Social media hours must be between 0 and 24"
        return True, ""
    except (KeyError, TypeError) as e:
        return False, str(e)
