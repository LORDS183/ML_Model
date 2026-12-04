"""
app.py
------
Streamlit Web Application: Machine Learning Model for Predicting Time to Exhaustion (TTE)
Under Hot Environmental Conditions.

Based on: Naito et al. (2024), Journal of Physiological Anthropology.
Work Plan: Predicting Endurance Capacity in the Heat from Pre-Exercise Data.
"""

import os
import streamlit as st
import pandas as pd
import numpy as np

# Page configuration
st.set_page_config(
    page_title="TTE Prediction in the Heat | ML Research Dashboard",
    page_icon="🏃‍♂️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling for Academic & Professional Polish
st.markdown("""
<style>
    .main-header {
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
        color: #1a365d;
        margin-bottom: 0px;
    }
    .sub-header {
        color: #4a5568;
        font-size: 1.1rem;
        margin-bottom: 20px;
    }
    .kpi-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .kpi-title {
        font-size: 0.85rem;
        color: #718096;
        text-transform: uppercase;
        font-weight: 600;
        margin-bottom: 6px;
    }
    .kpi-val {
        font-size: 1.8rem;
        font-weight: 700;
        color: #2b6cb0;
        margin-bottom: 4px;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #a0aec0;
    }
    .prediction-card {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        color: white;
        border-radius: 12px;
        padding: 24px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.15);
        margin: 20px 0;
    }
    .pred-highlight {
        font-size: 2.8rem;
        font-weight: 800;
        color: #fbbf24;
        margin: 8px 0;
    }
    .pred-seconds {
        font-size: 1.3rem;
        color: #e2e8f0;
        font-weight: 500;
    }
    .uncertainty-badge {
        display: inline-block;
        background-color: rgba(255,255,255,0.18);
        border: 1px solid rgba(255,255,255,0.3);
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 0.85rem;
        margin-top: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Imports from modular codebase
from data_preprocessing import load_and_preprocess_data, get_features_and_target
from model_evaluation import evaluate_all_models_loao
from train_model import train_and_save_final_model
from prediction import load_model_bundle, predict_tte, format_seconds_to_min_sec
import visualization as viz


@st.cache_data(show_spinner=False)
def get_cached_data():
    raw_df, long_df = load_and_preprocess_data()
    X, y_log, y_sec, groups, feature_names = get_features_and_target(long_df)
    return raw_df, long_df, X, y_log, y_sec, groups, feature_names


@st.cache_resource(show_spinner=False)
def get_cached_model_bundle():
    return load_model_bundle()


# Load data and model bundle
try:
    raw_athletes_df, long_df, X, y_log, y_sec, groups, feature_names = get_cached_data()
    model_bundle = get_cached_model_bundle()
    cv_results_df = model_bundle["cv_results"]
    cv_predictions_dict = model_bundle["cv_predictions"]
    coef_summary = model_bundle["coef_summary"]
except Exception as e:
    st.error(f"Error initializing data or model: {e}")
    st.stop()


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================
st.sidebar.title("🏃‍♂️ Navigation")
menu = st.sidebar.radio(
    "Go to Section:",
    [
        "1. 🏠 Project Overview",
        "2. 📊 Dataset Exploration",
        "3. 🤖 Model Training & LOAO Validation",
        "4. 📈 Model Performance & Analytics",
        "5. ⏱️ Predict TTE for New Participant",
        "6. 🧠 Model Interpretation & Physiology",
        "7. 🔬 Research Limitations & Next Steps",
    ],
    index=4 # Default directly to prediction or overview
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Research Citation:**\n\n"
    "Naito et al. (2024). *'Elevated core temperature in addition to mental fatigue impairs "
    "aerobic exercise capacity in highly trained athletes in the heat.'*\n\n"
    "**Journal of Physiological Anthropology**, 43:30."
)

# ==========================================
# HEADER SECTION
# ==========================================
st.markdown("<h1 class='main-header'>Machine Learning Model for Predicting Time to Exhaustion (TTE) in the Heat</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-header'>Predicting human endurance capacity under severe environmental heat stress using non-invasive pre-exercise physiological measurements.</p>", unsafe_allow_html=True)

# Top KPI Metric Cards
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown("""
    <div class="kpi-card">
        <div class="kpi-title">Athletes Tested</div>
        <div class="kpi-val">7</div>
        <div class="kpi-sub">Tier 3 Highly Trained Male Athletes</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="kpi-card">
        <div class="kpi-title">Trial Observations</div>
        <div class="kpi-val">14</div>
        <div class="kpi-sub">7 SKIN (Control) + 7 HYP (Hyperthermia)</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="kpi-card">
        <div class="kpi-title">Evaluated Algorithms</div>
        <div class="kpi-val">5</div>
        <div class="kpi-sub">Linear, Ridge, SVR, RF & Baseline</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    best_r2 = cv_results_df.loc[cv_results_df["Algorithm"] == "Linear Regression", "R2"].values[0]
    best_rmse = cv_results_df.loc[cv_results_df["Algorithm"] == "Linear Regression", "RMSE (s)"].values[0]
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Best Validation R² (LOAO)</div>
        <div class="kpi-val">{best_r2:.2f}</div>
        <div class="kpi-sub">Linear Regression (RMSE: {best_rmse:.1f} s)</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ==============================================================================
# SECTION 1: PROJECT OVERVIEW
# ==============================================================================
if "1. 🏠 Project Overview" in menu:
    st.header("1. Project Overview & Research Context")
    
    st.markdown("""
    ### 🎯 Aim and Objectives
    During competitive sports events held in high ambient heat (e.g., Tokyo Olympics, summer marathons), 
    elevated core body temperature ($T_{re}$) combined with high skin temperature ($T_{sk}$) limits 
    aerobic exercise performance by reducing central nervous system drive to skeletal muscles and 
    accelerating cardiovascular strain.

    This project implements an end-to-end Machine Learning system based on the empirical study by 
    **Naito et al. (2024)** and its formal research work plan:
    
    1. **Strict Feature Auditing:** Restrict candidate predictors exclusively to measurements taken **BEFORE** the athlete commences exercise.
    2. **Multi-Algorithm Comparison:** Evaluate five models (Linear Regression, Ridge Regression, Support Vector Regression, Random Forest, and a Mean-only Baseline).
    3. **Leave-One-Athlete-Out Cross-Validation (LOAO):** Strictly hold out both trials (SKIN and HYP) of each athlete per fold to guarantee zero data leakage between repeated trials.
    4. **Interactive New Participant Inference:** Enable users to supply new physiological values to receive real-time TTE predictions in both seconds and minutes with pilot uncertainty bounds.
    """)

    st.subheader("Experimental Setup from Naito et al. (2024)")
    st.info("""
    - **Participants:** 7 highly trained young male athletes (Age: 22 ± 1 y, Height: 173.2 ± 2.4 cm, Body Mass: 67.11 ± 5.2 kg, VO2max: 63.7 ± 7.1 mL/kg/min).
    - **Conditions (Repeated-Measures):**
      1. **SKIN / Control Condition (CON):** 45-min seated exposure in a climatic chamber at 35°C & 60% RH. Skin temperature rises, rectal core temperature remains baseline (~37.0°C).
      2. **HYP / Hyperthermia Condition (HOT):** 45-min warm-water immersion at 40°C. Both skin and rectal core temperatures rise significantly (~37.7°C).
    - **Exercise Test:** Treadmill running at a fixed high relative intensity of **80% VO2max** until voluntary exhaustion in a hot chamber (35°C, 60% RH).
    - **Target Variable:** Time to Exhaustion (TTE in seconds).
    """)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Primary Predictors (Pre-Exercise Only)")
        st.markdown("""
        | Feature | Description | Dataset Column |
        |---|---|---|
        | **$VO_{2}max$** | Aerobic capacity (mL/kg/min) | `VO2max` |
        | **$T_{re}$** | Rectal temperature pre-run (°C) | `CONTTEpreTre` / `HOTTTEpreTre` |
        | **$TC$** | Thermal comfort pre-run (1 to 7) | `CONTTEpreTC` / `HOTTTEpreTC` |
        """)
    with col_b:
        st.markdown("#### Excluded Features (Data Leakage Prevention)")
        st.markdown("""
        - ❌ **Post-exercise values:** Sweat loss, post-run dehydration, salivary cortisol.
        - ❌ **Ceiling variables:** Final heart rate (HR ~190 bpm), final RPE (18-20).
        - ❌ **Height & Body Mass:** Spurious sample correlation ($r = -0.86$ between height & VO2max in 7 men).
        - ❌ **Participant ID:** Excluded from features to prevent identity memorization.
        """)


# ==============================================================================
# SECTION 2: DATASET EXPLORATION
# ==============================================================================
elif "2. 📊 Dataset Exploration" in menu:
    st.header("2. Exploratory Data Analysis (EDA)")

    tab1, tab2, tab3 = st.tabs(["📋 Cleaned Long-Format Dataset", "🔍 Summary Statistics", "👥 Raw 7-Athlete Data"])

    with tab1:
        st.markdown("##### Reshaped Long-Format Dataset (14 Athlete-Condition Observations)")
        st.markdown("Each athlete completed two trials: Control (`SKIN`) and Hyperthermia (`HYP`).")
        st.dataframe(long_df, use_container_width=True)
        st.caption("Target column: `tte` (Time to Exhaustion in seconds). Features: `vo2`, `tre`, `tc`.")

    with tab2:
        st.markdown("##### Descriptive Statistics (14 Observations)")
        st.dataframe(long_df[["vo2", "tre", "tc", "tte"]].describe().T.style.format("{:.2f}"), use_container_width=True)

        st.markdown("##### Target Variable Distribution (TTE)")
        st.plotly_chart(viz.plot_tte_distribution(long_df), use_container_width=True)

    with tab3:
        st.markdown("##### Original 7 Participants (Baseline Characteristics)")
        summary_subset = raw_athletes_df[["age", "height", "body mass", "VO2max", "CONTIME", "HOTTIME", "CONTTEpreTre", "HOTTTEpreTre"]]
        st.dataframe(summary_subset.style.format("{:.2f}"), use_container_width=True)

    st.markdown("---")
    st.subheader("Condition-Specific Comparison: SKIN vs. HYP")
    st.plotly_chart(viz.plot_control_vs_hot(raw_athletes_df), use_container_width=True)
    st.caption("Figure E: In all 7 athletes, core hyperthermia significantly shortened exercise duration (mean drop: 757s down to 538s, p = 0.028).")


# ==============================================================================
# SECTION 3: MODEL TRAINING & LOAO VALIDATION
# ==============================================================================
elif "3. 🤖 Model Training & LOAO Validation" in menu:
    st.header("3. Model Training & Leave-One-Athlete-Out (LOAO) Cross-Validation")

    st.markdown("""
    ### 🛡️ Why Leave-One-Athlete-Out Validation is Required
    Standard random K-Fold cross-validation would randomly assign observations to train and test sets. 
    Because each of the 7 athletes was tested twice (CON and HOT), random splitting would place one trial 
    in the training fold and the other in the test fold. The model could then easily memorize the athlete's 
    individual VO2max, resulting in severe data leakage and artificially inflated performance scores.
    
    **Leave-One-Athlete-Out (LOAO):**
    - Exactly 7 folds (one per athlete).
    - In each fold, **both trials** of the held-out athlete are completely withheld from training.
    - `StandardScaler` is fitted **strictly on the training 6 athletes** in each fold.
    - The model predicts log(TTE) on the unseen athlete and exponentiates to seconds.
    - All displayed validation results represent these true held-out out-of-fold predictions.
    """)

    st.subheader("Model Evaluation Summary Table")
    st.dataframe(
        cv_results_df.style.highlight_min(subset=["RMSE (s)", "MAE (s)", "MAPE (%)"], color="#d4edda")
                           .highlight_max(subset=["R2"], color="#d4edda")
                           .format({"R2": "{:.3f}", "RMSE (s)": "{:.1f}", "MAE (s)": "{:.1f}", "MAPE (%)": "{:.1f}%"}),
        use_container_width=True
    )

    st.plotly_chart(viz.plot_model_comparison(cv_results_df), use_container_width=True)

    st.subheader("Final Model Coefficients (Fitted on all 14 observations)")
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        st.markdown("#### Standardized Coefficients ($\beta$)")
        coef_df = pd.DataFrame({
            "Feature": ["VO2max (vo2)", "Pre-exercise Rectal Temp (tre)", "Pre-exercise Thermal Comfort (tc)"],
            "Standardized Coef (β)": [
                coef_summary["standardized_coefficients"]["vo2"],
                coef_summary["standardized_coefficients"]["tre"],
                coef_summary["standardized_coefficients"]["tc"]
            ],
            "Direction": ["Negative (Fitter runs faster -> heat accumulated faster)",
                          "Negative (Hotter start -> less thermal headroom)",
                          "Negative (Higher initial comfort -> slight secondary effect)"]
        })
        st.dataframe(coef_df.style.format({"Standardized Coef (β)": "{:.4f}"}), use_container_width=True)

    with col_c2:
        st.markdown("#### Unscaled Model Equation")
        b_vo2 = coef_summary["unscaled_coefficients"]["vo2"]
        b_tre = coef_summary["unscaled_coefficients"]["tre"]
        b_tc = coef_summary["unscaled_coefficients"]["tc"]
        intercept = coef_summary["intercept_log_scale"]
        st.code(
            f"ln(TTE) = {intercept:.4f}\n"
            f"         + ({b_vo2:.5f} * VO2max)\n"
            f"         + ({b_tre:.5f} * RectalTemp)\n"
            f"         + ({b_tc:.5f} * ThermalComfort)\n\n"
            f"Predicted TTE (seconds) = exp(ln(TTE))",
            language="text"
        )


# ==============================================================================
# SECTION 4: MODEL PERFORMANCE & ANALYTICS
# ==============================================================================
elif "4. 📈 Model Performance & Analytics" in menu:
    st.header("4. Model Performance & Diagnostic Analytics")
    
    model_choice = st.selectbox(
        "Select Model for Diagnostic Visualizations:",
        list(cv_predictions_dict.keys()),
        index=0
    )
    
    selected_preds_df = cv_predictions_dict[model_choice]

    st.markdown("---")
    col_g1, col_g2 = st.columns(2)
    with col_g1:
        st.plotly_chart(viz.plot_actual_vs_predicted(selected_preds_df, model_choice), use_container_width=True)
    with col_g2:
        st.plotly_chart(viz.plot_residuals(selected_preds_df, model_choice), use_container_width=True)

    st.markdown("---")
    st.plotly_chart(viz.plot_actual_vs_predicted_bars(selected_preds_df, model_choice), use_container_width=True)

    st.markdown("---")
    col_g3, col_g4 = st.columns(2)
    with col_g3:
        st.plotly_chart(viz.plot_participant_error_analysis(selected_preds_df, model_choice), use_container_width=True)
    with col_g4:
        st.plotly_chart(viz.plot_correlation_heatmap(long_df), use_container_width=True)

    st.markdown("---")
    st.plotly_chart(viz.plot_feature_relationships(long_df), use_container_width=True)


# ==============================================================================
# SECTION 5: PREDICT TTE FOR A NEW PARTICIPANT
# ==============================================================================
elif "5. ⏱️ Predict TTE for New Participant" in menu:
    st.header("5. Predict TTE for a New Participant")
    st.markdown("""
    Enter the participant's **pre-exercise measurements** below to generate an estimated Time to Exhaustion (TTE) 
    under the experimental heat stress protocol (35°C, 60% RH at 80% $VO_2max$).
    """)

    # Model selector for prediction
    pred_model_type = st.radio(
        "Select Predictive Model:",
        ["Linear Regression (Primary Research Model)", "Ridge Regression (Regularized Linear)"],
        horizontal=True
    )

    st.markdown("### 📥 Participant Pre-Exercise Inputs")
    with st.form("prediction_form"):
        col_inp1, col_inp2, col_inp3 = st.columns(3)
        
        with col_inp1:
            input_vo2 = st.number_input(
                "1. Maximal Oxygen Uptake (VO2max)",
                min_value=30.0,
                max_value=90.0,
                value=60.0,
                step=0.5,
                help="Maximal oxygen consumption in mL/kg/min (Dataset range: 52.2 - 71.6 mL/kg/min)."
            )
            st.caption("Unit: **mL/kg/min**")

        with col_inp2:
            input_tre = st.number_input(
                "2. Pre-exercise Rectal Temperature (Tre)",
                min_value=35.0,
                max_value=40.0,
                value=37.0,
                step=0.05,
                format="%.2f",
                help="Core temperature measured via rectal thermistor immediately before exercise. Normal rest: ~36.8-37.1°C; Hyperthermic: ~37.5-38.0°C."
            )
            st.caption("Unit: **°C**")

        with col_inp3:
            input_tc = st.slider(
                "3. Pre-exercise Thermal Comfort (TC)",
                min_value=1,
                max_value=7,
                value=3,
                step=1,
                help="Standard Gagge et al. 7-point scale: 1=Very uncomfortable, 2=Uncomfortable, 3=Slightly uncomfortable, 4=Comfortable, 7=Very comfortable."
            )
            tc_labels = {
                1: "1 - Very uncomfortable",
                2: "2 - Uncomfortable",
                3: "3 - Slightly uncomfortable",
                4: "4 - Neutral / Comfortable",
                5: "5 - Slightly comfortable",
                6: "6 - Comfortable",
                7: "7 - Very comfortable",
            }
            st.caption(f"Rating: **{tc_labels.get(input_tc)}**")

        predict_button = st.form_submit_button("🚀 PREDICT TTE", use_container_width=True)

    # Preset Example Buttons for quick testing
    st.markdown("##### Quick Load Reference Test Cases from Work Plan:")
    col_p1, col_p2, col_p3, col_p4 = st.columns(4)
    if col_p1.button("📋 Preset 1: VO2 60, Tre 37.0°C (Control-like)"):
        input_vo2, input_tre, input_tc, predict_button = 60.0, 37.0, 3, True
    if col_p2.button("🔥 Preset 2: VO2 60, Tre 37.7°C (Heat-immersed)"):
        input_vo2, input_tre, input_tc, predict_button = 60.0, 37.7, 3, True
    if col_p3.button("📋 Preset 3: VO2 70, Tre 37.0°C (High Fitness Control)"):
        input_vo2, input_tre, input_tc, predict_button = 70.0, 37.0, 3, True
    if col_p4.button("🔥 Preset 4: VO2 70, Tre 37.7°C (High Fitness Heat)"):
        input_vo2, input_tre, input_tc, predict_button = 70.0, 37.7, 3, True

    if predict_button:
        try:
            # Predict using model bundle
            res = predict_tte(input_vo2, input_tre, input_tc, model_bundle=model_bundle)
            
            # Prediction Result Card
            st.markdown(f"""
            <div class="prediction-card">
                <div style="text-transform: uppercase; letter-spacing: 1px; font-size: 0.9rem; opacity: 0.9;">
                    Predicted Time to Exhaustion (TTE)
                </div>
                <div class="pred-highlight">
                    {res['formatted_time']}
                </div>
                <div class="pred-seconds">
                    ⏱️ <b>{res['predicted_seconds']}</b> seconds ({res['predicted_minutes_decimal']} minutes)
                </div>
                <div class="uncertainty-badge">
                    Approximate Pilot Uncertainty Band (±CV RMSE): <b>{res['lower_bound_formatted']}</b> to <b>{res['upper_bound_formatted']}</b> (~±{res['approx_error_minutes']} min)
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Details Breakdown
            col_res1, col_res2 = st.columns(2)
            with col_res1:
                st.markdown("#### Input Summary")
                st.write(f"- **Maximal Oxygen Uptake ($VO_2max$):** {input_vo2:.1f} mL/kg/min")
                st.write(f"- **Pre-Exercise Rectal Temp ($T_{{re}}$):** {input_tre:.2f} °C")
                st.write(f"- **Thermal Comfort ($TC$):** {input_tc} / 7")
                st.write(f"- **Model Applied:** {res['model_name']}")

            with col_res2:
                st.markdown("#### Physiological Interpretation")
                st.info(res["interpretation"])

            if res["warnings"]:
                for warn in res["warnings"]:
                    st.warning(warn)

            st.caption(
                "⚠️ **Disclaimer:** This prediction is a research demonstration based on a pilot sample (n=7). "
                "The uncertainty band reflects empirical leave-one-athlete-out cross-validation error, not a medical or guaranteed prognosis."
            )

        except Exception as err:
            st.error(f"Prediction Error: {err}")


# ==============================================================================
# SECTION 6: MODEL INTERPRETATION & PHYSIOLOGY
# ==============================================================================
elif "6. 🧠 Model Interpretation & Physiology" in menu:
    st.header("6. Scientific Model Explainability & Physiology")

    st.markdown("""
    ### 🔬 Physiological Basis of Predictors
    
    #### 1. Why is $VO_2max$ a Primary Predictor?
    In this experiment, exercise intensity was clamped at a **relative workload of 80% of each athlete's individual $VO_2max$**.
    - An athlete with a higher $VO_2max$ (e.g., 71.6 mL/kg/min) must run at a significantly higher treadmill speed than an athlete with a lower $VO_2max$ (e.g., 52.2 mL/kg/min).
    - Running faster requires higher absolute oxygen turnover and therefore produces **metabolic heat at a significantly faster rate in Watts/kg**.
    - Because ambient conditions are severe (35°C, 60% RH), radiant and convective heat loss from the skin is severely restricted. Heat storage occurs faster, bringing the higher-$VO_2max$ runner to limiting core temperatures sooner.

    #### 2. Why Does Initial Rectal Temperature ($T_{re}$) Matter?
    - Core temperature sets the available **thermal headroom**.
    - Athletes starting at normothermia (~37.0°C) have roughly ~1.5°C to 2.0°C of safe thermal headroom before reaching critical core temperatures (~38.5 - 39.0°C) where central motor drive diminishes.
    - Athletes starting in a hyperthermic state (~37.7°C) have already consumed nearly half of their thermal headroom before taking a single stride!

    #### 3. Why Pre-Exercise Thermal Comfort ($TC$)?
    - Subjective thermal discomfort provides an early index of perceptual and psychological load that impacts exercise pacing and tolerance.
    
    ---
    ### 📐 Mathematical Foundations
    
    #### Why Log-Transformation: $\ln(\text{TTE})$?
    - Raw endurance durations are right-skewed and non-negative.
    - Fitting $\ln(\text{TTE})$ ensures that predictions remain strictly positive when back-transformed via $\exp()$.
    - A coefficient $\beta$ on the log scale has a clean multiplicative interpretation: e.g., $\beta = -0.15$ translates to roughly a $1 - e^{-0.15} \approx 14\%$ reduction in exercise duration per unit increase in standardized predictor.

    #### Evaluation Metric Definitions
    - **$R^2$ Score:** Proportion of total variance in observed TTE explained by held-out predictions ($1 - \frac{SS_{res}}{SS_{tot}}$).
    - **RMSE:** Root Mean Squared Error in seconds ($\sqrt{\frac{1}{n}\sum(y - \hat{y})^2}$), penalizing large prediction misses.
    - **MAE:** Mean Absolute Error in seconds ($\frac{1}{n}\sum|y - \hat{y}|$), representing typical miss in plain seconds.
    - **MAPE:** Mean Absolute Percentage Error ($\frac{100}{n}\sum\frac{|y - \hat{y}|}{y}$), capturing relative prediction error across short vs long trials.
    """)


# ==============================================================================
# SECTION 7: RESEARCH LIMITATIONS & NEXT STEPS
# ==============================================================================
elif "7. 🔬 Research Limitations & Next Steps" in menu:
    st.header("7. Research Limitations & Future Work")

    st.warning("""
    ### ⚠️ Crucial Scientific Limitations
    1. **Small Sample Size ($n = 7$ athletes, 14 trials):**
       - With seven athletes, individual participant idiosyncrasies exert considerable leverage on regression slopes.
       - A larger multi-center study is required before clinical or athletic deployment.
    2. **Narrow Demographic Cohort:**
       - All participants were young (20-23 years), male, highly trained (Tier 3 athletes), normotensive, and non-heat-acclimatized tested in winter.
       - **Results cannot and must not be generalized** to female athletes, recreational runners, master athletes, or heat-acclimatized populations.
    3. **Protocol-Specific Intensity (Relative 80% $VO_2max$):**
       - The observed negative correlation between $VO_2max$ and TTE is an artifact of the relative-intensity protocol. In a fixed-velocity race or self-paced time trial, a higher $VO_2max$ is typically advantageous.
    4. **Pilot Demonstration Status:**
       - This tool is strictly an exploratory scientific research prototype and must never be utilized for medical advice or safety-critical athletic decisions in high heat.
    """)

    st.info("""
    ### 🚀 Recommendations for Future Studies
    - Increase sample size to $n \ge 50$ with diverse athletic classifications and female cohorts.
    - Incorporate continuous physiological telemetry: continuous core temperature pills, continuous sweat rate sensors, and beat-to-beat ECG heart rate variability.
    - Evaluate fixed-velocity and time-trial protocols alongside relative-intensity endurance tests.
    - Apply Linear Mixed-Effects Models (LMM) with participant random intercepts to model between-athlete and within-athlete variance components explicitly.
    """)

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #718096; font-size: 0.85rem;'>"
    "Machine Learning Model for Time to Exhaustion (TTE) Prediction • Based on Naito et al. (2024) • Built with Python & Streamlit"
    "</div>",
    unsafe_allow_html=True
)
