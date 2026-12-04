"""
model_evaluation.py
-------------------
Implements Leave-One-Athlete-Out (LOAO) cross-validation across 7 athletes (14 trials)
and calculates out-of-fold performance metrics (R², RMSE, MAE, MAPE).

Algorithms compared:
1. Linear Regression (Primary research model)
2. Ridge Regression (alpha=1.0 - Regularized linear benchmark)
3. Support Vector Regression (RBF kernel)
4. Random Forest Regressor (Non-linear ensemble)
5. Mean Baseline (Simple average predictor)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneGroupOut


def calculate_metrics(y_true, y_pred):
    """
    Compute regression evaluation metrics on raw seconds:
    - R² Score: 1 - SS_res / SS_tot
    - RMSE: Root Mean Squared Error (seconds)
    - MAE: Mean Absolute Error (seconds)
    - MAPE: Mean Absolute Percentage Error (%)
    """
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    
    y_mean = np.mean(y_true)
    ss_tot = np.sum((y_true - y_mean) ** 2)
    ss_res = np.sum((y_true - y_pred) ** 2)
    
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mae = np.mean(np.abs(y_true - y_pred))
    mape = np.mean(np.abs(y_true - y_pred) / y_true) * 100.0
    
    return {
        "R2": r2,
        "RMSE (s)": rmse,
        "MAE (s)": mae,
        "MAPE (%)": mape,
    }


def get_model_definitions():
    """
    Returns dictionary of regression algorithms configured for small-sample stability.
    """
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0, random_state=42),
        "Support Vector Regression": SVR(kernel="rbf", C=10.0, epsilon=0.1),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=100, max_depth=3, min_samples_leaf=1, random_state=42
        ),
    }


def evaluate_all_models_loao(X, y_log, y_seconds, groups, long_df):
    """
    Executes Leave-One-Athlete-Out (LOAO) Cross-Validation.
    In each of the 7 folds:
      - 1 athlete (both SKIN and HYP trials = 2 observations) is held out as the test set.
      - 6 athletes (12 observations) form the training set.
      - StandardScaler is fitted ONLY on the training fold to prevent leakage.
      - Model is fitted on log(TTE).
      - Predictions are converted back using exp().
    
    Returns:
        results_df (pd.DataFrame): Summary table of metrics for all models.
        predictions_dict (dict): Out-of-fold predictions and residuals per model.
    """
    logo = LeaveOneGroupOut()
    models = get_model_definitions()
    
    results = []
    predictions_dict = {}
    
    n_samples = len(y_seconds)
    
    # 1. Evaluate Machine Learning Models
    for model_name, estimator in models.items():
        oof_preds = np.zeros(n_samples)
        
        for train_idx, test_idx in logo.split(X, y_log, groups):
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X.iloc[train_idx])
            X_test_scaled = scaler.transform(X.iloc[test_idx])
            
            # Fit on ln(TTE)
            estimator.fit(X_train_scaled, y_log[train_idx])
            
            # Predict in log scale, back-transform to seconds with exp()
            pred_log = estimator.predict(X_test_scaled)
            oof_preds[test_idx] = np.exp(pred_log)
            
        metrics = calculate_metrics(y_seconds, oof_preds)
        results.append({
            "Algorithm": model_name,
            "R2": round(metrics["R2"], 3),
            "RMSE (s)": round(metrics["RMSE (s)"], 1),
            "MAE (s)": round(metrics["MAE (s)"], 1),
            "MAPE (%)": round(metrics["MAPE (%)"], 1),
        })
        
        pred_df = long_df.copy()
        pred_df["Predicted_TTE"] = oof_preds
        pred_df["Residual"] = pred_df["tte"] - oof_preds
        pred_df["Abs_Error"] = np.abs(pred_df["Residual"])
        pred_df["Pct_Error"] = (pred_df["Abs_Error"] / pred_df["tte"]) * 100.0
        predictions_dict[model_name] = pred_df

    # 2. Evaluate Mean Baseline
    baseline_oof = np.zeros(n_samples)
    for train_idx, test_idx in logo.split(X, y_log, groups):
        # Predict the arithmetic mean TTE of the other 6 athletes
        baseline_oof[test_idx] = np.mean(y_seconds[train_idx])
        
    baseline_metrics = calculate_metrics(y_seconds, baseline_oof)
    results.append({
        "Algorithm": "Mean Baseline",
        "R2": round(baseline_metrics["R2"], 3),
        "RMSE (s)": round(baseline_metrics["RMSE (s)"], 1),
        "MAE (s)": round(baseline_metrics["MAE (s)"], 1),
        "MAPE (%)": round(baseline_metrics["MAPE (%)"], 1),
    })
    
    baseline_df = long_df.copy()
    baseline_df["Predicted_TTE"] = baseline_oof
    baseline_df["Residual"] = baseline_df["tte"] - baseline_oof
    baseline_df["Abs_Error"] = np.abs(baseline_df["Residual"])
    baseline_df["Pct_Error"] = (baseline_df["Abs_Error"] / baseline_df["tte"]) * 100.0
    predictions_dict["Mean Baseline"] = baseline_df

    results_df = pd.DataFrame(results)
    
    return results_df, predictions_dict


if __name__ == "__main__":
    from data_preprocessing import load_and_preprocess_data, get_features_and_target
    
    raw_df, long_df = load_and_preprocess_data()
    X, y, y_sec, groups, feats = get_features_and_target(long_df)
    
    results_df, preds_dict = evaluate_all_models_loao(X, y, y_sec, groups, long_df)
    print("=== MODEL EVALUATION SUMMARY (LOAO CROSS-VALIDATION) ===")
    print(results_df.to_string(index=False))
