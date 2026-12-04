"""
prediction.py
-------------
Inference and prediction engine for new participants.
Loads the serialized Scikit-learn pipeline, validates physiological inputs,
and returns Time to Exhaustion (TTE) in seconds and minutes with uncertainty indications.
"""

import os
import joblib
import numpy as np
import pandas as pd


def load_model_bundle(model_path=None):
    """
    Loads saved model bundle from disk. If not found, trains it automatically.
    """
    if model_path is None:
        model_path = os.path.join("models", "final_tte_model.joblib")
        
    if not os.path.exists(model_path):
        from train_model import train_and_save_final_model
        return train_and_save_final_model(output_path=model_path)
        
    return joblib.load(model_path)


def format_seconds_to_min_sec(seconds):
    """
    Convert total seconds into minutes and seconds string (e.g., '12 min 35 sec').
    """
    total_seconds = int(round(seconds))
    mins = total_seconds // 60
    secs = total_seconds % 60
    return f"{mins} min {secs:02d} sec"


def validate_inputs(vo2, tre, tc):
    """
    Validates entered physiological variables against realistic physiological boundaries.
    
    Returns:
        is_valid (bool): Whether inputs are within acceptable bounds.
        warnings (list): List of warning or error messages.
    """
    warnings = []
    
    # 1. VO2max validation (in dataset: 52.2 - 71.6 mL/kg/min)
    if vo2 is None or vo2 <= 0:
        warnings.append("VO2max must be a positive number.")
    elif vo2 < 30.0 or vo2 > 95.0:
        warnings.append(f"VO2max ({vo2} mL/kg/min) is outside normal human athletic ranges (30-95 mL/kg/min).")
    elif vo2 < 45.0 or vo2 > 80.0:
        warnings.append(f"Note: VO2max of {vo2} mL/kg/min is outside the study dataset range (52.2 - 71.6 mL/kg/min). Predictions are extrapolations.")

    # 2. Pre-exercise Rectal Temperature validation (in dataset: 36.7 - 38.0 °C)
    if tre is None or tre <= 0:
        warnings.append("Rectal temperature must be a valid positive reading.")
    elif tre < 35.0 or tre > 41.5:
        warnings.append(f"Rectal temperature ({tre} °C) is clinically implausible or represents severe hypothermia/hyperpyrexia.")
    elif tre < 36.5 or tre > 38.5:
        warnings.append(f"Note: Pre-exercise rectal temperature of {tre} °C is outside the typical study range (36.7 - 38.0 °C).")

    # 3. Pre-exercise Thermal Comfort validation (1 to 7 scale)
    # Scale: 1 = very uncomfortable, 4 = neutral, 7 = very comfortable
    if tc is None:
        warnings.append("Thermal comfort score is required.")
    elif tc < 1 or tc > 7:
        warnings.append(f"Thermal comfort ({tc}) must be on the 1-7 subjective rating scale (1=Very Uncomfortable, 7=Very Comfortable).")

    is_valid = len([w for w in warnings if "must" in w or "implausible" in w]) == 0
    return is_valid, warnings


def predict_tte(vo2, tre, tc, model_bundle=None):
    """
    Generates TTE prediction for a participant given their pre-exercise measurements.
    
    Args:
        vo2 (float): VO2max in mL/kg/min
        tre (float): Pre-exercise rectal temperature in °C
        tc (float): Pre-exercise thermal comfort (1-7 scale)
        model_bundle (dict, optional): Pre-loaded model bundle
        
    Returns:
        dict: Detailed prediction results, formatted time, and scientific annotations.
    """
    is_valid, warnings = validate_inputs(vo2, tre, tc)
    if not is_valid:
        raise ValueError("; ".join(warnings))

    if model_bundle is None:
        model_bundle = load_model_bundle()

    pipeline = model_bundle["pipeline"]
    feature_names = model_bundle.get("feature_names", ["vo2", "tre", "tc"])
    
    # Construct input dataframe
    input_df = pd.DataFrame([[float(vo2), float(tre), float(tc)]], columns=feature_names)
    
    # Predict ln(TTE) and back-transform to seconds with exp()
    pred_log = pipeline.predict(input_df)[0]
    predicted_seconds = float(np.exp(pred_log))
    
    # Format times
    formatted_time = format_seconds_to_min_sec(predicted_seconds)
    minutes_decimal = round(predicted_seconds / 60.0, 2)
    
    # Uncertainty estimation based on held-out Cross-Validation RMSE / MAE
    cv_rmse = model_bundle["coef_summary"].get("cv_rmse_seconds", 110.6)
    cv_mae = model_bundle["coef_summary"].get("cv_mae_seconds", 88.9)
    approx_error_sec = round(cv_rmse)
    
    lower_sec = max(60, round(predicted_seconds - approx_error_sec))
    upper_sec = round(predicted_seconds + approx_error_sec)
    
    lower_fmt = format_seconds_to_min_sec(lower_sec)
    upper_fmt = format_seconds_to_min_sec(upper_sec)
    
    # Physiological interpretation
    interpretation = generate_interpretation(vo2, tre, tc, predicted_seconds)

    return {
        "predicted_seconds": round(predicted_seconds, 1),
        "predicted_minutes_decimal": minutes_decimal,
        "formatted_time": formatted_time,
        "lower_bound_seconds": lower_sec,
        "upper_bound_seconds": upper_sec,
        "lower_bound_formatted": lower_fmt,
        "upper_bound_formatted": upper_fmt,
        "approx_error_seconds": approx_error_sec,
        "approx_error_minutes": round(approx_error_sec / 60.0, 1),
        "warnings": warnings,
        "interpretation": interpretation,
        "inputs": {
            "vo2": float(vo2),
            "tre": float(tre),
            "tc": float(tc)
        },
        "model_name": model_bundle.get("model_name", "Linear Regression")
    }


def generate_interpretation(vo2, tre, tc, pred_seconds):
    """
    Provides a concise, physiologically accurate explanation of the predicted endurance capacity.
    """
    reasons = []
    
    if tre >= 37.5:
        reasons.append(
            "Elevated pre-exercise core temperature reduces thermal headroom, accelerating the rate "
            "at which voluntary exhaustion is reached under high ambient heat."
        )
    else:
        reasons.append(
            "Baseline normothermic core temperature preserves thermal headroom, permitting longer "
            "heat storage before critical cardiovascular strain sets in."
        )

    if vo2 >= 65.0:
        reasons.append(
            "Because exercise intensity was fixed at 80% of VO2max, an athlete with a higher VO2max runs "
            "at a higher absolute velocity, generating metabolic heat more rapidly in relative terms."
        )
    else:
        reasons.append(
            "A moderate VO2max under the 80% relative workload results in a lower absolute rate of heat "
            "production, delaying the accumulation of thermal strain."
        )

    return " ".join(reasons)


if __name__ == "__main__":
    bundle = load_model_bundle()
    res = predict_tte(vo2=60.0, tre=37.0, tc=3.0, model_bundle=bundle)
    print("\n=== SAMPLE PREDICTION ===")
    print(f"Inputs: VO2max=60 mL/kg/min, Tre=37.0 °C, TC=3")
    print(f"Predicted TTE: {res['formatted_time']} ({res['predicted_seconds']} s)")
    print(f"Approx Error Band (±CV RMSE): {res['lower_bound_formatted']} to {res['upper_bound_formatted']}")
    print(f"Interpretation: {res['interpretation']}")
