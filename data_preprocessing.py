"""
data_preprocessing.py
---------------------
Data loading, cleaning, and preprocessing module for the TTE prediction project.
Based on Naito et al. (2024) dataset ("TB_2024_dataset.xlsx").

Responsibilities:
1. Load Excel / CSV dataset.
2. Exclude summary rows (Mean and SD).
3. Reshape from wide format (7 athletes, 98 columns) to long format (14 athlete-condition observations).
4. Extract primary pre-exercise predictors (VO2max, pre-exercise rectal temperature, thermal comfort).
5. Ensure strict audit against data leakage (no post-exercise variables).
"""

import os
import pandas as pd
import numpy as np


def find_dataset_file(custom_path=None):
    """
    Search for TB_2024_dataset in standard project directories.
    Supports both .xlsx and .csv formats.
    """
    if custom_path and os.path.exists(custom_path):
        return custom_path

    candidate_paths = [
        os.path.join("data", "TB_2024_dataset.xlsx"),
        "TB_2024_dataset.xlsx",
        os.path.join("data", "TB_2024_dataset.csv"),
        "TB_2024_dataset.csv",
    ]

    for path in candidate_paths:
        if os.path.exists(path):
            return path

    raise FileNotFoundError(
        "TB_2024_dataset file was not found in 'data/' or project root.\n"
        "Please place 'TB_2024_dataset.xlsx' in the 'data/' folder."
    )


def load_and_preprocess_data(filepath=None):
    """
    Load dataset, drop summary statistics rows, and reshape to long format.
    
    Returns:
        raw_athletes_df (pd.DataFrame): 7 rows of cleaned participant data (wide format).
        long_df (pd.DataFrame): 14 rows (7 athletes x 2 conditions: SKIN & HYP).
    """
    actual_path = find_dataset_file(filepath)
    
    # Load dataset depending on extension
    if actual_path.endswith(".csv"):
        df_raw = pd.read_csv(actual_path)
    else:
        df_raw = pd.read_excel(actual_path)
        
    # The dataset contains 7 athlete rows + 2 summary rows (mean and standard deviation).
    # We must strictly exclude the summary rows.
    raw_athletes_df = df_raw.iloc[:7].copy()
    
    # Verify the necessary columns exist
    required_cols = [
        "VO2max", 
        "CONTTEpreTre", "HOTTTEpreTre", 
        "CONTTEpreTC", "HOTTTEpreTC", 
        "CONTIME", "HOTTIME"
    ]
    missing_cols = [col for col in required_cols if col not in raw_athletes_df.columns]
    if missing_cols:
        raise KeyError(f"Expected physiological columns missing from dataset: {missing_cols}")

    # Reshape wide to long format (7 athletes x 2 conditions = 14 observations)
    rows = []
    for i, r in raw_athletes_df.iterrows():
        athlete_label = f"Athlete {int(i) + 1}"
        
        # 1. SKIN / Control Condition (CON)
        rows.append({
            "athlete_id": athlete_label,
            "athlete_num": int(i),
            "condition": "SKIN (Control)",
            "condition_code": 0,
            "vo2": float(r["VO2max"]),
            "tre": float(r["CONTTEpreTre"]),
            "tc": float(r["CONTTEpreTC"]),
            "tte": float(r["CONTIME"]),
        })
        
        # 2. HYP / Hyperthermia Condition (HOT)
        rows.append({
            "athlete_id": athlete_label,
            "athlete_num": int(i),
            "condition": "HYP (Hyperthermia)",
            "condition_code": 1,
            "vo2": float(r["VO2max"]),
            "tre": float(r["HOTTTEpreTre"]),
            "tc": float(r["HOTTTEpreTC"]),
            "tte": float(r["HOTTIME"]),
        })

    long_df = pd.DataFrame(rows)
    
    # Save an xlsx copy in data/ if missing and openpyxl is available
    excel_target = os.path.join("data", "TB_2024_dataset.xlsx")
    if not os.path.exists(excel_target):
        try:
            df_raw.to_excel(excel_target, index=False)
        except Exception:
            pass

    return raw_athletes_df, long_df


def get_features_and_target(long_df):
    """
    Extracts features matrix X, log-transformed target y, raw target y_seconds,
    and athlete grouping array for Leave-One-Athlete-Out validation.
    
    Predictors:
    - vo2: VO2max (mL/kg/min)
    - tre: Pre-exercise rectal temperature (°C)
    - tc:  Pre-exercise thermal comfort (1-7 scale)
    
    Target:
    - y: ln(TTE in seconds)
    - y_seconds: TTE in seconds
    """
    feature_names = ["vo2", "tre", "tc"]
    X = long_df[feature_names].copy()
    y = np.log(long_df["tte"].values)
    y_seconds = long_df["tte"].values
    groups = long_df["athlete_num"].values
    
    return X, y, y_seconds, groups, feature_names


if __name__ == "__main__":
    raw_df, long_df = load_and_preprocess_data()
    print("Preprocessing completed successfully!")
    print(f"Participants count: {len(raw_df)}")
    print(f"Observations count: {len(long_df)}")
    print("\nSample of reshaped long-form data:")
    print(long_df.head(6))
