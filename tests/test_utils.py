"""Unit tests for utils module."""

import pytest
from utils import (
    get_performance_category,
    get_performance_emoji,
    get_confidence_range,
    get_analytics_summary,
    prepare_prediction_csv,
    validate_inputs,
)


def test_get_performance_category():
    assert get_performance_category(35) == "Poor"
    assert get_performance_category(40) == "Poor"
    assert get_performance_category(50) == "Average"
    assert get_performance_category(60) == "Average"
    assert get_performance_category(70) == "Good"
    assert get_performance_category(80) == "Good"
    assert get_performance_category(85) == "Excellent"
    assert get_performance_category(100) == "Excellent"


def test_get_performance_emoji():
    assert get_performance_emoji("Poor") == "😓"
    assert get_performance_emoji("Average") == "😐"
    assert get_performance_emoji("Good") == "😊"
    assert get_performance_emoji("Excellent") == "🔥"


def test_get_confidence_range():
    lower, upper = get_confidence_range(0.9, 70)
    assert lower <= 70 <= upper
    assert upper - lower < 20  # R2=0.9 -> tight range
    lower2, upper2 = get_confidence_range(0.5, 70)
    assert upper2 - lower2 > upper - lower  # R2=0.5 -> wider range


def test_get_analytics_summary():
    import pandas as pd
    df = pd.DataFrame({"final_exam_score": [50, 60, 70, 80, 90]})
    stats = get_analytics_summary(df)
    assert stats["average"] == 70
    assert stats["min"] == 50
    assert stats["max"] == 90
    assert stats["count"] == 5


def test_prepare_prediction_csv():
    data = [{"predicted_score": 75, "category": "Good"}, {"predicted_score": 55, "category": "Average"}]
    df = prepare_prediction_csv(data)
    assert len(df) == 2
    assert list(df.columns) == ["predicted_score", "category"]


def test_validate_inputs_valid():
    valid, msg = validate_inputs({
        "study_hours_per_day": 5,
        "attendance_percentage": 85,
        "previous_exam_score": 65,
        "assignment_completion_rate": 80,
        "sleep_hours": 7,
        "social_media_hours": 2,
    })
    assert valid is True
    assert msg == ""


def test_validate_inputs_invalid_study_hours():
    valid, msg = validate_inputs({
        "study_hours_per_day": 25,  # invalid
        "attendance_percentage": 85,
        "previous_exam_score": 65,
        "assignment_completion_rate": 80,
        "sleep_hours": 7,
        "social_media_hours": 2,
    })
    assert valid is False
    assert "Study hours" in msg
