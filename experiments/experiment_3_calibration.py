"""
Experiment 3: Calibration Verification & Reliability Assessment
Produces publication-quality reliability diagrams (calibration curves) before and after adaptation,
and calculates:
- Expected Calibration Error (ECE)
- Adaptive Calibration Error (ACE)
- Calibration Intercept (alpha) & Slope (beta)
- Murphy's Brier Score Decomposition (Reliability, Resolution, Uncertainty)
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.calibration import calibration_curve

from src.models.base_models import get_base_model
from src.calibration.recalibration import PlattRecalibrator, TemperatureScaler, BetaRecalibrator
from src.calibration.metrics import compute_all_calibration_metrics
from src.pipeline.ramp_diabetes import RAMPDiabetesPipeline

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
TAB_DIR = os.path.join(RESULTS_DIR, "tables")


def run_experiment_3(seed=42):
    print("\n" + "="*70)
    print("RUNNING EXPERIMENT 3: Calibration Verification & Reliability Assessment")
    print("="*70)

    nhanes_df = pd.read_csv(os.path.join(PROCESSED_DIR, "nhanes_harmonized.csv"))
    brfss_df = pd.read_csv(os.path.join(PROCESSED_DIR, "brfss_harmonized.csv"))

    feature_cols = [
        "HighBP", "HighChol", "BMI", "Smoker", "Stroke",
        "HeartDiseaseorAttack", "PhysActivity", "GenHlth", "Sex", "Age"
    ]
    target_col = "Diabetes_binary"

    X_source = nhanes_df[feature_cols].values
    y_source = nhanes_df[target_col].values
    X_target_all = brfss_df[feature_cols].values
    y_target_all = brfss_df[target_col].values

    # Train / Test splits
    X_src_train, _, y_src_train, _ = train_test_split(
        X_source, y_source, test_size=0.20, random_state=seed, stratify=y_source
    )
    X_pool, X_test, y_pool, y_test = train_test_split(
        X_target_all[:30000], y_target_all[:30000], test_size=10000, random_state=seed, stratify=y_target_all[:30000]
    )

    # 1. Base Model on NHANES
    base_xgb = get_base_model("xgboost", random_state=seed).fit(X_src_train, y_src_train)
    probs_test_unadapted = base_xgb.predict_proba(X_test)[:, 1]

    # Acquire small adaptation set of B=100
    ramp = RAMPDiabetesPipeline(base_model_type="xgboost", budget=100, random_state=seed)
    ramp.f_base = base_xgb
    ramp.adapt_target(X_pool, y_pool)
    probs_test_ramp = ramp.predict_probabilities(X_test)

    # Baselines on same target queries
    probs_pool_base = base_xgb.predict_proba(X_pool)[:, 1]
    selected_idx = ramp.sampler.select_queries(X_pool, probs_pool_base, 100)
    X_LT, y_LT = X_pool[selected_idx], y_pool[selected_idx]
    p_LT_base = probs_pool_base[selected_idx]

    # Temperature Scaling
    temp_scaler = TemperatureScaler().fit(p_LT_base, y_LT)
    probs_test_temp = temp_scaler.predict_proba(probs_test_unadapted)

    # Beta Calibration
    beta_cal = BetaRecalibrator().fit(p_LT_base, y_LT)
    probs_test_beta = beta_cal.predict_proba(probs_test_unadapted)

    # Platt Scaling
    platt_cal = PlattRecalibrator(lambda_shrink=0.0).fit(p_LT_base, y_LT)
    probs_test_platt = platt_cal.predict_proba(probs_test_unadapted)

    models = {
        "Unadapted Source (NHANES->BRFSS)": probs_test_unadapted,
        "Temperature Scaling (Guo 2017)": probs_test_temp,
        "Beta Calibration (Kull 2019)": probs_test_beta,
        "Platt Scaling (Steyerberg 2004)": probs_test_platt,
        "RAMP-Diabetes Maintenance (Proposed)": probs_test_ramp
    }

    metrics_list = []
    for name, p in models.items():
        m = compute_all_calibration_metrics(y_test, p)
        metrics_list.append({
            "Method": name,
            "ECE": m["ece"],
            "ACE": m["ace"],
            "Calibration Intercept": m["calibration_intercept"],
            "Calibration Slope": m["calibration_slope"],
            "Brier Score": m["brier_score"],
            "Brier Reliability": m["brier_reliability"],
            "Brier Resolution": m["brier_resolution"],
            "Brier Uncertainty": m["brier_uncertainty"]
        })

    df_calib = pd.DataFrame(metrics_list)
    csv_path = os.path.join(TAB_DIR, "experiment_3_calibration_metrics.csv")
    df_calib.to_csv(csv_path, index=False)
    print(f"Saved Experiment 3 calibration metrics table to {csv_path}")
    print("\nCalibration Comparison Results:")
    print(df_calib[["Method", "ECE", "ACE", "Calibration Intercept", "Calibration Slope", "Brier Score"]].to_string())

    # Plotting Reliability Diagrams
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    colors = {
        "Unadapted Source (NHANES->BRFSS)": "#d62728",
        "Temperature Scaling (Guo 2017)": "#ff7f0e",
        "Beta Calibration (Kull 2019)": "#2ca02c",
        "Platt Scaling (Steyerberg 2004)": "#1f77b4",
        "RAMP-Diabetes Maintenance (Proposed)": "#800000"
    }

    # Left: Reliability Curves
    axes[0].plot([0, 1], [0, 1], "k--", label="Perfect Calibration", alpha=0.8, lw=1.8)
    for name, p in models.items():
        prob_true, prob_pred = calibration_curve(y_test, p, n_bins=10, strategy="uniform")
        axes[0].plot(prob_pred, prob_true, marker="o", lw=2.2, label=name, color=colors[name])

    axes[0].set_title("(a) Reliability Diagram (Calibration Curves)", fontsize=13, weight="bold")
    axes[0].set_xlabel("Mean Predicted Risk", fontsize=11)
    axes[0].set_ylabel("Observed Event Rate", fontsize=11)
    axes[0].set_xlim(-0.02, 1.02)
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].legend(frameon=True, fontsize=9.5, loc="upper left")

    # Right: Predicted Probability Histograms (Distribution Shift & Extremity)
    bins = np.linspace(0, 1, 25)
    axes[1].hist(probs_test_unadapted, bins=bins, alpha=0.45, color="#d62728", label="Unadapted Probabilities", density=True)
    axes[1].hist(probs_test_ramp, bins=bins, alpha=0.55, color="#800000", label="RAMP-Diabetes Probabilities", density=True)
    axes[1].set_title("(b) Predicted Risk Distribution Shift", fontsize=13, weight="bold")
    axes[1].set_xlabel("Predicted Probability p", fontsize=11)
    axes[1].set_ylabel("Density", fontsize=11)
    axes[1].legend(frameon=True, fontsize=10, loc="upper right")

    plt.tight_layout()
    fig_png = os.path.join(FIG_DIR, "fig_exp3_calibration_reliability.png")
    fig_pdf = os.path.join(FIG_DIR, "fig_exp3_calibration_reliability.pdf")
    plt.savefig(fig_png, dpi=300, bbox_inches="tight")
    plt.savefig(fig_pdf, bbox_inches="tight")
    plt.close()
    print(f"Saved Experiment 3 figures to {fig_png} and {fig_pdf}")
    return df_calib


if __name__ == "__main__":
    run_experiment_3()
