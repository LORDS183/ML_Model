"""
train_model.py
--------------
Trains the final Time to Exhaustion (TTE) prediction model on all 14 observations
and serializes the pipeline using Joblib.

Uses:
- Features: VO2max (vo2), pre-exercise rectal temperature (tre), thermal comfort (tc)
- Scaler: StandardScaler
- Target: ln(TTE in seconds)
- Primary Algorithm: Linear Regression (with optional Ridge support)
- Serialized to: 'models/final_tte_model.joblib'
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge

from data_preprocessing import load_and_preprocess_data, get_features_and_target
from model_evaluation import evaluate_all_models_loao


def train_and_save_final_model(model_type="linear", output_path=None):
    """
    Fits final regression pipeline on all 14 observations and saves it to disk.
    
    Args:
        model_type (str): 'linear' for LinearRegression or 'ridge' for Ridge(alpha=1.0)
        output_path (str): Filepath to save the model. Defaults to 'models/final_tte_model.joblib'
    """
    if output_path is None:
        os.makedirs("models", exist_ok=True)
        output_path = os.path.join("models", "final_tte_model.joblib")

    # 1. Load preprocessed data
    raw_df, long_df = load_and_preprocess_data()
    X, y_log, y_sec, groups, feature_names = get_features_and_target(long_df)

    # 2. Run LOAO cross-validation to capture out-of-fold validation metrics
    cv_results_df, cv_predictions_dict = evaluate_all_models_loao(X, y_log, y_sec, groups, long_df)

    # 3. Instantiate model
    if model_type.lower() == "ridge":
        regressor = Ridge(alpha=1.0, random_state=42)
        model_name = "Ridge Regression (alpha=1.0)"
    else:
        regressor = LinearRegression()
        model_name = "Linear Regression"

    # 4. Construct Scikit-Learn Pipeline
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", regressor)
    ])

    # 5. Fit pipeline on all 14 participant-condition observations
    pipeline.fit(X, y_log)

    # Extract model coefficients for scientific interpretability
    scaler = pipeline.named_steps["scaler"]
    fitted_model = pipeline.named_steps["model"]
    
    std_coefs = fitted_model.coef_
    intercept = fitted_model.intercept_
    
    # Original unscaled coefficients: beta_orig = beta_std / scaler.scale_
    orig_coefs = std_coefs / scaler.scale_

    coef_summary = {
        "features": feature_names,
        "standardized_coefficients": dict(zip(feature_names, std_coefs)),
        "unscaled_coefficients": dict(zip(feature_names, orig_coefs)),
        "intercept_log_scale": float(intercept),
        "mean_training_tte_seconds": float(np.mean(y_sec)),
        "cv_rmse_seconds": float(cv_results_df.loc[cv_results_df["Algorithm"] == model_name, "RMSE (s)"].values[0]),
        "cv_mae_seconds": float(cv_results_df.loc[cv_results_df["Algorithm"] == model_name, "MAE (s)"].values[0]),
        "cv_r2": float(cv_results_df.loc[cv_results_df["Algorithm"] == model_name, "R2"].values[0]),
    }

    # 6. Package complete bundle for standalone prediction and reproducibility
    model_bundle = {
        "pipeline": pipeline,
        "model_name": model_name,
        "feature_names": feature_names,
        "coef_summary": coef_summary,
        "cv_results": cv_results_df,
        "cv_predictions": cv_predictions_dict,
        "raw_athletes": raw_df,
        "long_df": long_df,
    }

    joblib.dump(model_bundle, output_path)
    print(f"Final model successfully trained and saved to: {output_path}")
    print(f"Algorithm: {model_name}")
    print(f"LOAO CV R²: {coef_summary['cv_r2']:.3f} | RMSE: {coef_summary['cv_rmse_seconds']:.1f}s | MAE: {coef_summary['cv_mae_seconds']:.1f}s")
    print("Standardized Coefficients:")
    for feat, coef in coef_summary["standardized_coefficients"].items():
        print(f"  - {feat}: {coef:.4f}")

    return model_bundle


if __name__ == "__main__":
    train_and_save_final_model(model_type="linear")
