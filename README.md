# Predicting Endurance Capacity in the Heat from Pre-Exercise Physiological Data

### A Machine Learning Research Project Based on Naito et al. (2025)
**Journal of Physiological Anthropology (2024) 43:30**  
*Paper Title:* "Elevated core temperature in addition to mental fatigue impairs aerobic exercise capacity in highly trained athletes in the heat."

---

## 📖 1. Project Overview

During strenuous exercise in hot environments (e.g., 35°C, 60% relative humidity), elevated body core temperature ($T_c$ / $T_{re}$) and skin temperature ($T_{sk}$) impair aerobic capacity. This project builds a scientifically sound, beginner-friendly Machine Learning system to predict an athlete's **Time to Exhaustion (TTE)**, in seconds and minutes, using **strictly pre-exercise physiological measurements**.

### Core Methodology Highlights:
- **Zero Data Leakage:** Only baseline and pre-exercise variables are used ($VO_2max$, pre-run rectal temperature, and pre-run thermal comfort). All post-exercise measurements (sweat rate, dehydration, post-run heart rate, exhaustion RPE) are rigorously excluded.
- **Leave-One-Athlete-Out (LOAO) Cross-Validation:** Since the 7 participants completed two trials each (SKIN/Control and HYP/Hyperthermia = 14 observations), standard random cross-validation would cause data leakage. We evaluate performance across 7 folds where both trials of the held-out athlete are completely unseen by the training fold.
- **Log-Scale Modeling:** Models are trained on $\ln(\text{TTE})$ to preserve non-negativity and capture multiplicative physiological strain, with predictions exponentiated back to physical seconds.
- **Interactive UI Dashboard:** A Streamlit web application providing diagnostic charts (Actual vs. Predicted, Residuals, Model Comparison, Paired Condition drops) and an interactive manual prediction interface.

---

## 🗂️ 2. Project Directory Structure

```text
ml_model/
│
├── app.py                   # Streamlit interactive research dashboard & prediction UI
├── train_model.py           # Pipeline training and serialization to Joblib
├── data_preprocessing.py    # Excel loading, row filtering, and wide-to-long reshaping
├── model_evaluation.py      # LOAO cross-validation & evaluation metrics (R², RMSE, MAE, MAPE)
├── prediction.py            # Inference engine with input validation and uncertainty bounds
├── visualization.py         # Publication-grade interactive Plotly visualization suite
├── requirements.txt         # Required Python packages
│
├── data/
│   ├── TB_2024_dataset.xlsx # Cleaned Excel dataset (7 athletes x 2 conditions)
│   └── TB_2024_dataset.csv  # CSV version for cross-platform portability
│
├── models/
│   └── final_tte_model.joblib # Serialized Scikit-Learn pipeline & metadata bundle
│
└── README.md                # Comprehensive documentation and presentation guide
```

---

## ⚙️ 3. Installation & Setup

### Prerequisites
- Python 3.9, 3.10, or 3.11 installed on your computer.
- VS Code or your preferred terminal.

### Step 1: Clone or Navigate to the Project Folder
Open your terminal or command prompt in the project directory:
```bash
cd path/to/ml_model
```

### Step 2: Install Dependencies
Install all required libraries using `pip`:
```bash
pip install -r requirements.txt
```
*(On systems with multiple Python versions, use `py -3.11 -m pip install -r requirements.txt`)*

---

## 🚀 4. How to Run the Project

### 1. Run Data Preprocessing Test
Verify dataset loading and reshaping from wide to long format:
```bash
python data_preprocessing.py
```
*Expected Output:* Confirms 7 participants, excludes 2 summary rows, and displays 14 long-format observations.

### 2. Run Model Evaluation (LOAO Cross-Validation)
Evaluate all five regression algorithms under Leave-One-Athlete-Out validation:
```bash
python model_evaluation.py
```
*Expected Output:*
```text
=== MODEL EVALUATION SUMMARY (LOAO CROSS-VALIDATION) ===
                Algorithm     R2  RMSE (s)  MAE (s)  MAPE (%)
        Linear Regression  0.835     110.6     88.9      14.3
         Ridge Regression  0.820     115.6     96.2      14.8
Support Vector Regression  0.287     229.9    169.1      24.4
  Random Forest Regressor  0.165     248.9    165.0      21.4
            Mean Baseline -0.261     305.8    238.0      38.1
```

### 3. Train and Save the Final Model
Fit the Scikit-learn pipeline on all 14 observations and save it to `models/final_tte_model.joblib`:
```bash
python train_model.py
```

### 4. Test Inference for a New Participant
Test the standalone prediction function:
```bash
python prediction.py
```

### 5. Launch the Streamlit Web Application
Launch the interactive web application in your browser:
```bash
streamlit run app.py
```
The browser will automatically open at `http://localhost:8501`.

---

## 📊 5. Key Empirical Results & Physiological Insights

| Algorithm | LOAO $R^2$ | RMSE (seconds) | MAE (seconds) | MAPE (%) | Finding |
|---|---|---|---|---|---|
| **Linear Regression (Primary)** | **0.835** | **110.6 s** | **88.9 s** | **14.3%** | **Best overall predictor**; transparent physiological coefficients. |
| **Ridge Regression ($\alpha=1.0$)** | **0.820** | **115.6 s** | **96.2 s** | **14.8%** | Regularized stability; closely tied with Linear Regression. |
| **Support Vector Regression (RBF)** | 0.287 | 229.9 s | 169.1 s | 24.4% | Overfits on small sample ($n=14$), weak extrapolation. |
| **Random Forest Regressor** | 0.165 | 248.9 s | 165.0 s | 21.4% | Step-like splits cannot extrapolate continuous physiological trends. |
| **Mean Baseline** | -0.261 | 305.8 s | 238.0 s | 38.1% | Confirms predictors carry substantial signal over simple guessing. |

### Physiological Reasons for Model Signs:
1. **$VO_2max$ ($\beta = -0.287$):** The protocol clamped treadmill speed to **80% of individual $VO_2max$**. Fitter runners run at higher absolute speeds and thus produce metabolic heat at a faster absolute rate (Watts/kg). In uncompensable heat (35°C, 60% RH), heat storage is faster, reaching limiting exhaustion temperatures sooner.
2. **Pre-exercise Rectal Temperature ($\beta = -0.153$):** Rectal temperature dictates available thermal headroom. Starting hot (~37.7°C vs ~37.0°C) consumes ~50% of allowable core heat storage before running begins.
3. **Pre-exercise Thermal Comfort ($\beta = -0.072$):** Early perceptual strain informs pacing and voluntary exercise tolerance.

---

## 🎤 6. Guide: How to Demonstrate in a Research Presentation

When demonstrating this project in your internship or academic presentation:

1. **Start with the Research Problem (Slide 1):** Explain that heat stroke and thermal exhaustion are critical dangers in hot-climate sports events. Mention Naito et al. (2024).
2. **Explain the Machine Learning Challenge (Slide 2):**
   - Extreme small-sample challenge: $n=7$ athletes, 14 trials.
   - Explain why standard K-Fold CV fails (repeated measures of the same athlete causes leakage) and how **Leave-One-Athlete-Out (LOAO)** solves it.
   - Explain why flexible models (Random Forest, SVR) fail on 14 points, while a biologically grounded linear model with log transformation excels.
3. **Show the Web Application Live (Screen Share / Demo):**
   - Navigate to **"2. Dataset Exploration"** and show the paired comparison where all 7 athletes suffered an endurance drop in hyperthermia.
   - Navigate to **"3. Model Training & LOAO Validation"** and show the metric table and standardized coefficients.
   - Navigate to **"4. Model Performance & Analytics"** to showcase:
     - *Figure A (Actual vs. Predicted):* Points clustering along the $y = x$ line.
     - *Figure C (Residuals):* Unbiased error distribution.
   - Navigate to **"5. Predict TTE for New Participant"**:
     - Click **Preset 1 (Control-like: VO2 60, Tre 37.0°C)** $\rightarrow$ Predicted TTE is ~**13 min 55 sec** (834 s).
     - Click **Preset 2 (Heat-immersed: VO2 60, Tre 37.7°C)** $\rightarrow$ Predicted TTE drops to ~**10 min 34 sec** (634 s), an immediate **~24% reduction** demonstrating the effect of pre-heating!
     - Point out the pilot uncertainty band ($\pm 110$ s / ~$\pm 1.8$ min).
4. **Discuss Limitations Candidly (Slide 4):**
   - Remind the audience that this is a research demonstration on 7 highly trained young male athletes, not medical advice.

---

## 📜 7. Scientific Limitations & Ethics Disclaimer

- **Sample Size:** $n = 7$ participants is an exploratory pilot dataset. Slopes are sensitive to single-athlete leverage.
- **Demographics:** Results apply strictly to young, male, non-heat-acclimatized Tier-3 athletes tested in winter under relative 80% $VO_2max$ treadmill protocols.
- **Safety Notice:** This model is designed for physiological research and academic modeling. It must **not** be used as clinical software or as medical guidance for exercising in dangerous environmental heat.
