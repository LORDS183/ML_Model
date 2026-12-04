"""
visualization.py
----------------
Generates interactive, publication-grade scientific visualizations using Plotly.
Covers all analytical and diagnostic requirements outlined in the research work plan.

Visualizations:
A. Actual vs Predicted TTE (Scatter plot with y=x reference line)
B. Actual vs Predicted Comparison (Grouped bar chart per participant/trial)
C. Residual Plot (Actual - Predicted with zero-error reference line)
D. Model Comparison (R², MAE, RMSE, MAPE across all 5 models)
E. Control vs Hot Condition Comparison (Paired slope/connected dot chart)
F. TTE Distribution (Histogram & Box plot)
G. Feature Relationships (VO2max, Rectal Temp, Thermal Comfort vs TTE)
H. Participant-wise Prediction Error Analysis
I. Correlation Heatmap (Physiological predictors & TTE)
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# Color palette for research presentation
COLOR_SKIN = "#1f77b4"     # Cool blue for Control (SKIN)
COLOR_HYP = "#d62728"      # Warm crimson for Hyperthermia (HYP)
COLOR_PRED = "#ff7f0e"     # Amber orange for Predictions
COLOR_PRIMARY = "#2ca02c"  # Emerald green for highlights
THEME_TEMPLATE = "plotly_white"


def plot_actual_vs_predicted(pred_df, model_name="Linear Regression"):
    """
    A. Actual vs Predicted TTE Scatter Plot.
    Plots held-out predictions against true values with y = x reference line.
    """
    fig = go.Figure()

    # Perfect prediction line (y = x)
    min_val = min(pred_df["tte"].min(), pred_df["Predicted_TTE"].min()) - 30
    max_val = max(pred_df["tte"].max(), pred_df["Predicted_TTE"].max()) + 30
    
    fig.add_trace(go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode="lines",
        line=dict(color="gray", dash="dash", width=2),
        name="Perfect Prediction (y = x)",
        hoverinfo="skip"
    ))

    # Add SKIN points
    skin_mask = pred_df["condition"].str.contains("SKIN")
    fig.add_trace(go.Scatter(
        x=pred_df.loc[skin_mask, "tte"],
        y=pred_df.loc[skin_mask, "Predicted_TTE"],
        mode="markers",
        marker=dict(size=11, color=COLOR_SKIN, symbol="circle", line=dict(width=1, color="black")),
        text=pred_df.loc[skin_mask, "athlete_id"],
        customdata=np.stack((
            pred_df.loc[skin_mask, "vo2"],
            pred_df.loc[skin_mask, "tre"],
            pred_df.loc[skin_mask, "tc"],
            pred_df.loc[skin_mask, "Abs_Error"]
        ), axis=-1),
        hovertemplate="<b>%{text} (SKIN)</b><br>" +
                      "Actual TTE: %{x:.0f} s<br>" +
                      "Predicted TTE: %{y:.0f} s<br>" +
                      "Abs Error: %{customdata[3]:.0f} s<br>" +
                      "VO2max: %{customdata[0]:.1f} | Tre: %{customdata[1]:.2f}°C | TC: %{customdata[2]}<extra></extra>",
        name="SKIN (Control)"
    ))

    # Add HYP points
    hyp_mask = pred_df["condition"].str.contains("HYP")
    fig.add_trace(go.Scatter(
        x=pred_df.loc[hyp_mask, "tte"],
        y=pred_df.loc[hyp_mask, "Predicted_TTE"],
        mode="markers",
        marker=dict(size=11, color=COLOR_HYP, symbol="diamond", line=dict(width=1, color="black")),
        text=pred_df.loc[hyp_mask, "athlete_id"],
        customdata=np.stack((
            pred_df.loc[hyp_mask, "vo2"],
            pred_df.loc[hyp_mask, "tre"],
            pred_df.loc[hyp_mask, "tc"],
            pred_df.loc[hyp_mask, "Abs_Error"]
        ), axis=-1),
        hovertemplate="<b>%{text} (HYP)</b><br>" +
                      "Actual TTE: %{x:.0f} s<br>" +
                      "Predicted TTE: %{y:.0f} s<br>" +
                      "Abs Error: %{customdata[3]:.0f} s<br>" +
                      "VO2max: %{customdata[0]:.1f} | Tre: %{customdata[1]:.2f}°C | TC: %{customdata[2]}<extra></extra>",
        name="HYP (Hyperthermia)"
    ))

    fig.update_layout(
        title=f"A. Actual vs. Predicted TTE — {model_name} (LOAO Held-Out Folds)",
        xaxis_title="Observed Time to Exhaustion (seconds)",
        yaxis_title="Predicted Time to Exhaustion (seconds)",
        template=THEME_TEMPLATE,
        legend=dict(yanchor="top", y=0.98, xanchor="left", x=0.02),
        margin=dict(l=40, r=40, t=50, b=40),
        height=480,
    )
    return fig


def plot_actual_vs_predicted_bars(pred_df, model_name="Linear Regression"):
    """
    B. Actual vs. Predicted Grouped Bar Chart across all 14 observations.
    """
    display_df = pred_df.copy()
    display_df["Trial_Label"] = display_df["athlete_id"] + " (" + display_df["condition"].apply(
        lambda x: "SKIN" if "SKIN" in x else "HYP"
    ) + ")"
    
    # Sort by athlete_num and condition
    display_df = display_df.sort_values(by=["athlete_num", "condition_code"])

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=display_df["Trial_Label"],
        y=display_df["tte"],
        name="Actual TTE",
        marker_color="#2b5c8f",
        text=display_df["tte"].round(0).astype(int),
        textposition="outside"
    ))
    fig.add_trace(go.Bar(
        x=display_df["Trial_Label"],
        y=display_df["Predicted_TTE"],
        name="Predicted TTE",
        marker_color="#e28743",
        text=display_df["Predicted_TTE"].round(0).astype(int),
        textposition="outside"
    ))

    fig.update_layout(
        title=f"B. Observation-by-Observation Comparison: Actual vs. Predicted TTE ({model_name})",
        xaxis_title="Participant & Trial Condition",
        yaxis_title="Time to Exhaustion (seconds)",
        barmode="group",
        template=THEME_TEMPLATE,
        xaxis_tickangle=-45,
        margin=dict(l=40, r=40, t=50, b=80),
        height=480,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig


def plot_residuals(pred_df, model_name="Linear Regression"):
    """
    C. Prediction Error / Residual Plot.
    Residual = Actual - Predicted TTE.
    """
    fig = go.Figure()

    # Zero error line
    min_x = pred_df["Predicted_TTE"].min() - 40
    max_x = pred_df["Predicted_TTE"].max() + 40
    fig.add_trace(go.Scatter(
        x=[min_x, max_x],
        y=[0, 0],
        mode="lines",
        line=dict(color="red", dash="dash", width=2),
        name="Zero Error Line",
        hoverinfo="skip"
    ))

    # Scatter points with error stems
    fig.add_trace(go.Scatter(
        x=pred_df["Predicted_TTE"],
        y=pred_df["Residual"],
        mode="markers",
        marker=dict(
            size=11,
            color=pred_df["Residual"],
            colorscale="RdBu",
            showscale=True,
            colorbar=dict(title="Residual (s)"),
            line=dict(width=1, color="black")
        ),
        text=pred_df["athlete_id"] + " (" + pred_df["condition"] + ")",
        hovertemplate="<b>%{text}</b><br>Predicted: %{x:.0f} s<br>Residual: %{y:.0f} s<extra></extra>",
        name="Observation Residual"
    ))

    fig.update_layout(
        title=f"C. Model Residual Plot: (Actual - Predicted) vs. Predicted TTE ({model_name})",
        xaxis_title="Predicted Time to Exhaustion (seconds)",
        yaxis_title="Residual Error: (Actual - Predicted) in seconds",
        template=THEME_TEMPLATE,
        margin=dict(l=40, r=40, t=50, b=40),
        height=450,
    )
    return fig


def plot_model_comparison(results_df):
    """
    D. Multi-metric Bar Charts comparing R², MAE, RMSE, and MAPE across all algorithms.
    """
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("R² Score (Higher is Better)", "RMSE in seconds (Lower is Better)",
                        "MAE in seconds (Lower is Better)", "MAPE in % (Lower is Better)")
    )

    colors = ["#2ca02c" if "Linear" in name or "Ridge" in name else "#4b6584" for name in results_df["Algorithm"]]

    # 1. R2
    fig.add_trace(
        go.Bar(x=results_df["Algorithm"], y=results_df["R2"], marker_color=colors,
               text=results_df["R2"], textposition="outside", name="R²"),
        row=1, col=1
    )

    # 2. RMSE
    fig.add_trace(
        go.Bar(x=results_df["Algorithm"], y=results_df["RMSE (s)"], marker_color=colors,
               text=results_df["RMSE (s)"], textposition="outside", name="RMSE"),
        row=1, col=2
    )

    # 3. MAE
    fig.add_trace(
        go.Bar(x=results_df["Algorithm"], y=results_df["MAE (s)"], marker_color=colors,
               text=results_df["MAE (s)"], textposition="outside", name="MAE"),
        row=2, col=1
    )

    # 4. MAPE
    fig.add_trace(
        go.Bar(x=results_df["Algorithm"], y=results_df["MAPE (%)"], marker_color=colors,
               text=results_df["MAPE (%)"].astype(str) + "%", textposition="outside", name="MAPE"),
        row=2, col=2
    )

    fig.update_layout(
        title_text="D. Comparative Algorithm Benchmark (Leave-One-Athlete-Out Cross-Validation)",
        showlegend=False,
        template=THEME_TEMPLATE,
        height=600,
        margin=dict(l=40, r=40, t=70, b=60),
    )
    fig.update_xaxes(tickangle=-30)
    return fig


def plot_control_vs_hot(raw_athletes_df):
    """
    E. Paired Comparison of Control (SKIN) vs Hyperthermia (HOT) condition.
    Displays the endurance impairment across all 7 athletes.
    """
    fig = go.Figure()

    # Draw connection lines for each athlete
    for idx, row in raw_athletes_df.iterrows():
        athlete_label = f"Athlete {idx + 1}"
        con_time = row["CONTIME"]
        hot_time = row["HOTTIME"]
        pct_drop = ((hot_time - con_time) / con_time) * 100

        fig.add_trace(go.Scatter(
            x=["SKIN (Control)", "HYP (Hyperthermia)"],
            y=[con_time, hot_time],
            mode="lines+markers",
            line=dict(color="rgba(120, 120, 120, 0.6)", width=2),
            marker=dict(size=10, color=[COLOR_SKIN, COLOR_HYP]),
            name=athlete_label,
            text=[f"{athlete_label}: {con_time:.0f}s", f"{athlete_label}: {hot_time:.0f}s ({pct_drop:.1f}%)"],
            hoverinfo="text"
        ))

    # Add Mean Markers
    mean_con = raw_athletes_df["CONTIME"].mean()
    mean_hot = raw_athletes_df["HOTTIME"].mean()
    fig.add_trace(go.Scatter(
        x=["SKIN (Control)", "HYP (Hyperthermia)"],
        y=[mean_con, mean_hot],
        mode="lines+markers+text",
        line=dict(color="black", width=4, dash="solid"),
        marker=dict(size=14, color="black", symbol="star"),
        name="Group Mean",
        text=[f"Mean: {mean_con:.0f}s", f"Mean: {mean_hot:.0f}s (-28.9%)"],
        textposition=["top center", "bottom center"],
        hoverinfo="skip"
    ))

    fig.update_layout(
        title="E. Exercise Time to Exhaustion: SKIN vs. HYP Trial (n = 7 Athletes)",
        xaxis_title="Experimental Condition",
        yaxis_title="Time to Exhaustion (seconds)",
        template=THEME_TEMPLATE,
        height=480,
        margin=dict(l=40, r=40, t=50, b=40),
    )
    return fig


def plot_tte_distribution(long_df):
    """
    F. Distribution of Time to Exhaustion (Histogram & Box Plot).
    """
    fig = make_subplots(rows=1, cols=2, subplot_titles=("TTE Distribution (Histogram)", "TTE by Condition (Box Plot)"))

    fig.add_trace(
        go.Histogram(x=long_df["tte"], nbinsx=7, marker_color="#3498db", opacity=0.85, name="TTE Histogram"),
        row=1, col=1
    )

    fig.add_trace(
        go.Box(x=long_df["condition"], y=long_df["tte"], marker_color="#e74c3c", boxmean=True, name="Condition Box"),
        row=1, col=2
    )

    fig.update_layout(
        title="F. Distribution of Observed Endurance Capacity (TTE)",
        template=THEME_TEMPLATE,
        showlegend=False,
        height=420,
        margin=dict(l=40, r=40, t=50, b=40),
    )
    fig.update_xaxes(title_text="TTE (seconds)", row=1, col=1)
    fig.update_yaxes(title_text="Count", row=1, col=1)
    fig.update_yaxes(title_text="TTE (seconds)", row=1, col=2)
    return fig


def plot_feature_relationships(long_df):
    """
    G. Scatter plots showing the 3 physiological predictors against TTE with trendlines.
    """
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=(
            "VO2max vs. TTE (r = -0.66)",
            "Pre-Run Rectal Temp vs. TTE (r = -0.35)",
            "Pre-Run Thermal Comfort vs. TTE"
        )
    )

    color_seq = [COLOR_SKIN if "SKIN" in c else COLOR_HYP for c in long_df["condition"]]

    # 1. VO2max vs TTE
    fig.add_trace(
        go.Scatter(
            x=long_df["vo2"], y=long_df["tte"],
            mode="markers+text",
            marker=dict(size=10, color=color_seq, line=dict(width=1, color="black")),
            text=long_df["athlete_id"],
            textposition="top right",
            hovertemplate="VO2max: %{x:.1f} mL/kg/min<br>TTE: %{y:.0f} s<extra></extra>",
            name="VO2max"
        ),
        row=1, col=1
    )

    # 2. Rectal Temp vs TTE
    fig.add_trace(
        go.Scatter(
            x=long_df["tre"], y=long_df["tte"],
            mode="markers+text",
            marker=dict(size=10, color=color_seq, line=dict(width=1, color="black")),
            text=long_df["athlete_id"],
            textposition="top right",
            hovertemplate="Rectal Temp: %{x:.2f} °C<br>TTE: %{y:.0f} s<extra></extra>",
            name="Rectal Temp"
        ),
        row=1, col=2
    )

    # 3. Thermal Comfort vs TTE
    fig.add_trace(
        go.Scatter(
            x=long_df["tc"], y=long_df["tte"],
            mode="markers+text",
            marker=dict(size=10, color=color_seq, line=dict(width=1, color="black")),
            text=long_df["athlete_id"],
            textposition="top right",
            hovertemplate="Thermal Comfort: %{x}<br>TTE: %{y:.0f} s<extra></extra>",
            name="Thermal Comfort"
        ),
        row=1, col=3
    )

    fig.update_layout(
        title="G. Relationships Between Physiological Predictors and Endurance Capacity (TTE)",
        showlegend=False,
        template=THEME_TEMPLATE,
        height=450,
        margin=dict(l=40, r=40, t=60, b=40),
    )
    fig.update_xaxes(title_text="VO2max (mL/kg/min)", row=1, col=1)
    fig.update_xaxes(title_text="Pre-exercise Rectal Temp (°C)", row=1, col=2)
    fig.update_xaxes(title_text="Thermal Comfort Score (1-7)", row=1, col=3)
    fig.update_yaxes(title_text="Time to Exhaustion (s)", row=1, col=1)
    return fig


def plot_participant_error_analysis(pred_df, model_name="Linear Regression"):
    """
    H. Participant-wise prediction error analysis (Absolute and Percentage error).
    """
    grouped = pred_df.groupby("athlete_id").agg({
        "Abs_Error": "mean",
        "Pct_Error": "mean",
        "tte": "mean",
        "Predicted_TTE": "mean"
    }).reset_index()

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Mean Absolute Error per Athlete (s)", "Mean Percentage Error per Athlete (%)")
    )

    fig.add_trace(
        go.Bar(x=grouped["athlete_id"], y=grouped["Abs_Error"], marker_color="#16a085",
               text=grouped["Abs_Error"].round(0).astype(int), textposition="outside", name="MAE (s)"),
        row=1, col=1
    )

    fig.add_trace(
        go.Bar(x=grouped["athlete_id"], y=grouped["Pct_Error"], marker_color="#d35400",
               text=grouped["Pct_Error"].round(1).astype(str) + "%", textposition="outside", name="MAPE (%)"),
        row=1, col=2
    )

    fig.update_layout(
        title=f"H. Participant-Wise Leave-One-Athlete-Out Prediction Error ({model_name})",
        showlegend=False,
        template=THEME_TEMPLATE,
        height=430,
        margin=dict(l=40, r=40, t=60, b=40),
    )
    return fig


def plot_correlation_heatmap(long_df):
    """
    I. Correlation Heatmap between predictors and TTE.
    """
    corr_subset = long_df[["vo2", "tre", "tc", "tte"]].copy()
    corr_subset.columns = ["VO2max", "Pre-Run Rectal Temp", "Thermal Comfort", "TTE (seconds)"]
    corr_matrix = corr_subset.corr().round(2)

    fig = px.imshow(
        corr_matrix,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
        title="I. Pearson Correlation Heatmap: Predictors vs. Endurance Capacity (TTE)"
    )

    fig.update_layout(
        template=THEME_TEMPLATE,
        height=450,
        margin=dict(l=40, r=40, t=60, b=40),
    )
    return fig
