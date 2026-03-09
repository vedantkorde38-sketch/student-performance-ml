"""
Student Performance Prediction - Model Training Pipeline
Preprocessing, model training, evaluation, and saving the best model.
Beginner-friendly with clear comments at each step.
"""

import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import json
import joblib
from datetime import datetime

def load_or_generate_dataset():
    """
    Load dataset.csv. If it doesn't exist, generate it first.
    Returns: DataFrame with student performance data
    """
    if not os.path.exists('dataset.csv'):
        print("dataset.csv not found. Generating synthetic dataset...")
        import subprocess
        subprocess.run([sys.executable, 'generate_dataset.py'], check=True)
    return pd.read_csv('dataset.csv')


def encode_categorical(df):
    """
    Encode categorical variables: internet_access, parental_education_level, extra_coaching_classes
    Uses Label Encoding for ordinal/nominal categories
    Returns: (encoded_df, encoders_dict) for use during prediction
    """
    df_encoded = df.copy()

    # Label encoders for each categorical column
    encoders = {}

    # Internet access: Yes=1, No=0
    encoders['internet_access'] = LabelEncoder()
    df_encoded['internet_access'] = encoders['internet_access'].fit_transform(df_encoded['internet_access'])

    # Parental education: None=0, School=1, Graduate=2, Postgraduate=3 (ordinal)
    encoders['parental_education_level'] = LabelEncoder()
    df_encoded['parental_education_level'] = encoders['parental_education_level'].fit_transform(
        df_encoded['parental_education_level']
    )

    # Extra coaching: Yes=1, No=0
    encoders['extra_coaching_classes'] = LabelEncoder()
    df_encoded['extra_coaching_classes'] = encoders['extra_coaching_classes'].fit_transform(
        df_encoded['extra_coaching_classes']
    )

    return df_encoded, encoders


def prepare_features_and_target(df):
    """
    Separate features (X) and target (y).
    Target: final_exam_score
    """
    feature_columns = [
        'study_hours_per_day', 'attendance_percentage', 'previous_exam_score',
        'assignment_completion_rate', 'internet_access', 'parental_education_level',
        'extra_coaching_classes', 'sleep_hours', 'social_media_hours'
    ]
    X = df[feature_columns]
    y = df['final_exam_score']
    return X, y


def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    """
    Train three regression models and evaluate with MAE, RMSE, R²
    Returns: (best_model, results_dict, best_model_name)
    """
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
    }

    results = {}
    best_model = None
    best_r2 = -np.inf
    best_name = ''

    for name, model in models.items():
        # Train
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Evaluate
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        results[name] = {'MAE': mae, 'RMSE': rmse, 'R2': r2}

        if r2 > best_r2:
            best_r2 = r2
            best_model = model
            best_name = name

    return best_model, results, best_name


def get_feature_importance(model, feature_names):
    """
    Get feature importance from Random Forest.
    For Linear Regression, returns coefficient magnitudes.
    """
    if hasattr(model, 'feature_importances_'):
        return dict(zip(feature_names, model.feature_importances_))
    elif hasattr(model, 'coef_'):
        return dict(zip(feature_names, np.abs(model.coef_)))
    return {}


def main():
    """Main training pipeline."""
    print("=" * 50)
    print("Student Performance Model Training")
    print("=" * 50)

    # Step 1: Load data
    df = load_or_generate_dataset()
    print(f"\nLoaded {len(df)} rows")

    # Step 2: Encode categorical variables
    df_encoded, encoders = encode_categorical(df)
    print("Encoded categorical variables")

    # Step 3: Prepare X and y
    X, y = prepare_features_and_target(df_encoded)
    feature_names = list(X.columns)

    # Step 4: Train-test split (80-20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Step 5: Scale numeric features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Step 6: Train and evaluate models
    print("\nTraining models...")
    best_model, results, best_name = train_and_evaluate_models(
        X_train_scaled, X_test_scaled, y_train, y_test
    )

    # Print results
    print("\nModel Performance:")
    for name, metrics in results.items():
        marker = " [BEST]" if name == best_name else ""
        print(f"  {name}{marker}: MAE={metrics['MAE']:.2f}, RMSE={metrics['RMSE']:.2f}, R2={metrics['R2']:.3f}")

    print(f"\nBest model: {best_name}")

    # Step 7: Save model, scaler, encoders, and metadata
    model_package = {
        'model': best_model,
        'scaler': scaler,
        'encoders': encoders,
        'feature_names': feature_names,
        'r2_score': results[best_name]['R2'],
        'rmse': results[best_name]['RMSE']
    }
    joblib.dump(model_package, 'model.pkl')
    print("\nSaved model.pkl")

    # Feature importance (use Random Forest for interpretability)
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train_scaled, y_train)
    importance = get_feature_importance(rf_model, feature_names)
    joblib.dump(importance, 'feature_importance.pkl')
    print("Saved feature_importance.pkl")

    # Save model metrics for app (model comparison UI)
    metrics_export = {
        'best_model': best_name,
        'trained_at': datetime.now().isoformat(),
        'models': {name: {'MAE': round(m['MAE'], 2), 'RMSE': round(m['RMSE'], 2), 'R2': round(m['R2'], 3)}
                  for name, m in results.items()}
    }
    with open('model_metrics.json', 'w', encoding='utf-8') as f:
        json.dump(metrics_export, f, indent=2)
    print("Saved model_metrics.json")

    print("\n" + "=" * 50)
    print("Training complete!")
    print("=" * 50)


if __name__ == '__main__':
    main()
