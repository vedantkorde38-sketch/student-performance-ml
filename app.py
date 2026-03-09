"""
Student Performance Prediction System (India) - Production-Ready App
Fixed for Windows compatibility - uses Agg backend to prevent hanging.
"""

import os
import sys

# CRITICAL: Use non-GUI matplotlib backend before any plot - prevents app from hanging on Windows
import matplotlib
matplotlib.use("Agg")

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import json

# Add project root to path for utils import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import (
    get_performance_category,
    get_performance_emoji,
    get_confidence_range,
    get_analytics_summary,
    prepare_prediction_csv,
    run_prediction,
)

# ============ PAGE CONFIG (must be first Streamlit command) ============
st.set_page_config(
    page_title="Student Performance Prediction | India",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Get project directory for reliable file paths
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_model():
    """Load trained model. Returns None if not found."""
    path = os.path.join(PROJECT_DIR, "model.pkl")
    try:
        return joblib.load(path)
    except (FileNotFoundError, OSError):
        return None


def load_data():
    """Load dataset. Returns None if not found."""
    path = os.path.join(PROJECT_DIR, "dataset.csv")
    try:
        return pd.read_csv(path)
    except (FileNotFoundError, OSError):
        return None


def load_metrics():
    """Load model metrics for display."""
    path = os.path.join(PROJECT_DIR, "model_metrics.json")
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


def load_feature_importance():
    """Load feature importance for charts."""
    path = os.path.join(PROJECT_DIR, "feature_importance.pkl")
    try:
        return joblib.load(path)
    except (FileNotFoundError, OSError):
        return None


def get_combined_data(df, predictions):
    """Combine original dataset with session predictions."""
    if not predictions:
        return df.copy()
    pred_rows = [{
        "study_hours_per_day": p["study_hours"],
        "attendance_percentage": p["attendance"],
        "previous_exam_score": p["previous_score"],
        "assignment_completion_rate": p["assignment_rate"],
        "internet_access": p["internet"],
        "parental_education_level": p["parental_edu"],
        "extra_coaching_classes": p["coaching"],
        "sleep_hours": p["sleep"],
        "social_media_hours": p["social_media"],
        "final_exam_score": p["predicted_score"],
    } for p in predictions]
    return pd.concat([df, pd.DataFrame(pred_rows)], ignore_index=True)


def create_charts(df, importance_dict=None):
    """Create visualization charts. Uses Agg backend - no blocking."""
    plt.ioff()  # Ensure non-interactive mode
    colors = ["#667eea", "#764ba2", "#f093fb", "#4facfe", "#43e97b", "#fa709a"]

    if importance_dict:
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        sorted_imp = dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
        ax1.barh(list(sorted_imp.keys()), list(sorted_imp.values()), color=colors[: len(sorted_imp)])
        ax1.set_title("Top Features Affecting Performance", fontweight="bold")
        ax1.invert_yaxis()
        plt.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(10, 6))
    scatter = ax2.scatter(
        df["study_hours_per_day"], df["final_exam_score"],
        c=df["final_exam_score"], cmap="viridis", alpha=0.7, s=50
    )
    ax2.set_xlabel("Study Hours per Day")
    ax2.set_ylabel("Final Exam Score")
    ax2.set_title("Study Hours vs Final Exam Score", fontweight="bold")
    plt.colorbar(scatter, ax=ax2, label="Score")
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    fig3, ax3 = plt.subplots(figsize=(10, 8))
    sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="RdYlGn", center=0, fmt=".2f", ax=ax3)
    ax3.set_title("Feature Correlation Heatmap", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig3)
    plt.close(fig3)

    fig4, ax4 = plt.subplots(figsize=(10, 6))
    ax4.hist(df["final_exam_score"], bins=25, color="#667eea", edgecolor="white", alpha=0.8)
    mean_val = df["final_exam_score"].mean()
    ax4.axvline(mean_val, color="#fa709a", linestyle="--", linewidth=2, label=f"Mean: {mean_val:.1f}")
    ax4.set_xlabel("Final Exam Score")
    ax4.set_ylabel("Frequency")
    ax4.set_title("Distribution of Final Exam Scores", fontweight="bold")
    ax4.legend()
    plt.tight_layout()
    st.pyplot(fig4)
    plt.close(fig4)
    plt.ion()  # Restore interactive mode if needed elsewhere


# ============ MAIN APP ============
def main():
    # Title - prominent and first
    st.title("Student Performance Prediction System")
    st.markdown("### Made for India | Predict final exam scores from study habits and environment")
    st.markdown("---")

    # Load model and data
    model_pkg = load_model()
    df = load_data()
    metrics = load_metrics()

    # Handle missing model
    if not model_pkg:
        st.error("**Model not found.** Run this command first: `python train_model.py`")
        st.info("Or run `python setup.py` to generate dataset and train the model.")
        return

    # Sidebar - All inputs
    st.sidebar.header("Enter Student Details")
    study_hours = st.sidebar.slider("Study Hours per Day", 1.0, 12.0, 5.0, 0.5)
    attendance = st.sidebar.slider("Attendance %", 40.0, 100.0, 85.0, 1.0)
    previous_score = st.sidebar.slider("Previous Exam Score", 30.0, 95.0, 65.0, 1.0)
    assignment_rate = st.sidebar.slider("Assignment Completion %", 20.0, 100.0, 80.0, 1.0)
    internet_access = st.sidebar.selectbox("Internet Access", ["Yes", "No"])
    parental_edu = st.sidebar.selectbox("Parental Education", ["None", "School", "Graduate", "Postgraduate"])
    extra_coaching = st.sidebar.selectbox("Extra Coaching Classes", ["Yes", "No"])
    sleep_hours = st.sidebar.slider("Sleep Hours", 4.0, 10.0, 7.0, 0.5)
    social_media = st.sidebar.slider("Social Media Hours", 0.0, 8.0, 2.0, 0.5)

    # Prediction button
    if st.sidebar.button("Predict Score", type="primary"):
        with st.spinner("Predicting..."):
            result = run_prediction(
                model_pkg, study_hours, attendance, previous_score, assignment_rate,
                internet_access, parental_edu, extra_coaching, sleep_hours, social_media,
            )
        if result:
            pred, category, lower, upper = result
            emoji = get_performance_emoji(category)
            r2 = model_pkg["r2_score"]
            st.success("Prediction complete!")
            st.markdown(f"""
            <div style="background:linear-gradient(145deg,#667eea,#764ba2);border-radius:20px;padding:30px;text-align:center;margin:20px 0;">
                <p style="font-size:3rem;font-weight:700;color:white;">{pred:.1f}</p>
                <p style="font-size:1.5rem;color:white;">{emoji} {category}</p>
                <p style="color:rgba(255,255,255,0.9);">Confidence: {lower:.1f} - {upper:.1f} (R2 = {r2:.3f})</p>
            </div>
            """, unsafe_allow_html=True)
            if "predictions" not in st.session_state:
                st.session_state.predictions = []
            st.session_state.predictions.append({
                "study_hours": study_hours, "attendance": attendance, "previous_score": previous_score,
                "assignment_rate": assignment_rate, "internet": internet_access, "parental_edu": parental_edu,
                "coaching": extra_coaching, "sleep": sleep_hours, "social_media": social_media,
                "predicted_score": round(pred, 1), "category": category,
            })
        else:
            st.error("Prediction failed. Check model and inputs.")

    st.markdown("---")

    # Analytics Dashboard
    if df is not None:
        predictions = st.session_state.get("predictions", [])
        combined_df = get_combined_data(df, predictions)
        stats = get_analytics_summary(combined_df)
        st.subheader("Analytics Dashboard")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Average Score", stats["average"])
        col2.metric("Min Score", stats["min"])
        col3.metric("Max Score", stats["max"])
        col4.metric("Total Records", stats["count"])
        if predictions:
            st.caption(f"Includes {len(predictions)} prediction(s) from this session")
    else:
        st.warning("Dataset not found. Run `python generate_dataset.py` to create it.")

    st.markdown("---")
    st.subheader("Charts")
    if df is not None:
        imp = load_feature_importance()
        create_charts(get_combined_data(df, st.session_state.get("predictions", [])), imp)
    else:
        st.info("Load dataset to view charts.")

    st.markdown("---")
    st.subheader("Dataset Preview")
    if df is not None:
        preview_df = get_combined_data(df, st.session_state.get("predictions", []))
        st.dataframe(preview_df.tail(100), use_container_width=True)
    else:
        st.info("No dataset loaded.")

    # Download predictions
    if st.session_state.get("predictions"):
        st.markdown("---")
        st.subheader("Download Predictions")
        pred_df = prepare_prediction_csv(st.session_state["predictions"])
        st.download_button("Download Predictions as CSV", pred_df.to_csv(index=False), "predictions.csv", "text/csv")

    # Model info
    st.markdown("---")
    with st.expander("Model Information"):
        if metrics:
            st.write(f"**Best Model:** {metrics.get('best_model', 'N/A')}")
            trained = metrics.get("trained_at", "N/A")
            st.write(f"**Trained:** {str(trained)[:19]}")
            st.write("**Model Comparison:**")
            for name, m in metrics.get("models", {}).items():
                st.write(f"- {name}: MAE={m['MAE']}, RMSE={m['RMSE']}, R2={m['R2']}")
        else:
            st.info("Run `python train_model.py` to see model metrics.")

    st.markdown("---")
    st.caption("Student Performance Prediction System | ML Portfolio Project")


if __name__ == "__main__":
    main()
