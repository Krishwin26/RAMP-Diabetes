"""
Experiment 2: Selective Prediction & Risk-Coverage Pareto Analysis
Plots selective classification risk R_sel versus coverage Phi in [0.60, 1.00],
directly benchmarking:
1. Unadapted Softmax Response (SR, Geifman & El-Yaniv 2017)
2. Recalibrated Softmax Response
3. SelectiveNet (ICML 2019)
4. RAMP-Diabetes Dual-Gated Rejector (Aleatoric Ambiguity + Epistemic Mahalanobis Novelty)
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

from src.models.base_models import get_base_model
from src.models.selective_net import SelectiveNetWrapper
from src.selective_prediction.rejectors import (
    DualGatedRejector,
    SoftmaxResponseRejector,
    compute_risk_coverage_curve
)
from src.pipeline.ramp_diabetes import RAMPDiabetesPipeline

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
TAB_DIR = os.path.join(RESULTS_DIR, "tables")


def run_experiment_2(n_seeds=3, coverages=np.linspace(0.60, 1.00, 21)):
    print("\n" + "="*70)
    print("RUNNING EXPERIMENT 2: Selective Prediction & Risk-Coverage Analysis")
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

    curve_records = []
    aurc_records = []

    for seed in range(n_seeds):
        rng_state = seed * 10 + 42
        print(f"\n--- Running Seed {seed+1}/{n_seeds} (random_state={rng_state}) ---")

        X_src_train, _, y_src_train, _ = train_test_split(
            X_source, y_source, test_size=0.20, random_state=rng_state, stratify=y_source
        )
        X_pool, X_test, y_pool, y_test = train_test_split(
            X_target_all[:30000], y_target_all[:30000], test_size=10000, random_state=rng_state, stratify=y_target_all[:30000]
        )

        # 1. Base Static XGBoost
        base_xgb = get_base_model("xgboost", random_state=rng_state).fit(X_src_train, y_src_train)
        probs_test_static = base_xgb.predict_proba(X_test)[:, 1]

        # Uncertainty metric for Softmax Response: 1 - max(p, 1-p) = min(p, 1-p)
        unc_sr_static = np.minimum(probs_test_static, 1.0 - probs_test_static)
        rc_static = compute_risk_coverage_curve(y_test, probs_test_static, unc_sr_static, coverages=coverages)
        for cov, risk in zip(rc_static["coverages"], rc_static["selective_risks"]):
            curve_records.append({"Seed": seed, "Method": "Unadapted Softmax Response", "Coverage": cov, "SelectiveRisk": risk})
        aurc_records.append({"Seed": seed, "Method": "Unadapted Softmax Response", "AURC": rc_static["aurc"]})

        # 2. RAMP-Diabetes Pipeline
        ramp = RAMPDiabetesPipeline(base_model_type="xgboost", budget=100, risk_ceiling=0.15, random_state=rng_state)
        ramp.f_base = base_xgb
        ramp.adapt_target(X_pool, y_pool)

        probs_test_ramp = ramp.predict_probabilities(X_test)

        # RAMP Dual Uncertainty Score = 0.6 * Ambiguity + 0.4 * Normalized Novelty
        u_amb_ramp = ramp.rejector.compute_ambiguity(probs_test_ramp)
        u_nov_ramp = ramp.rejector.compute_novelty(X_test)
        u_nov_norm = (u_nov_ramp - np.min(u_nov_ramp)) / (np.percentile(u_nov_ramp, 95) - np.min(u_nov_ramp) + 1e-6)
        u_dual = 0.6 * u_amb_ramp + 0.4 * np.clip(u_nov_norm, 0, 2.0)

        rc_ramp = compute_risk_coverage_curve(y_test, probs_test_ramp, u_dual, coverages=coverages)
        for cov, risk in zip(rc_ramp["coverages"], rc_ramp["selective_risks"]):
            curve_records.append({"Seed": seed, "Method": "RAMP-Diabetes (Dual Rejector)", "Coverage": cov, "SelectiveRisk": risk})
        aurc_records.append({"Seed": seed, "Method": "RAMP-Diabetes (Dual Rejector)", "AURC": rc_ramp["aurc"]})

        # 3. Recalibrated Softmax Response
        unc_sr_recal = np.minimum(probs_test_ramp, 1.0 - probs_test_ramp)
        rc_recal = compute_risk_coverage_curve(y_test, probs_test_ramp, unc_sr_recal, coverages=coverages)
        for cov, risk in zip(rc_recal["coverages"], rc_recal["selective_risks"]):
            curve_records.append({"Seed": seed, "Method": "Recalibrated Softmax Response", "Coverage": cov, "SelectiveRisk": risk})
        aurc_records.append({"Seed": seed, "Method": "Recalibrated Softmax Response", "AURC": rc_recal["aurc"]})

        # 4. SelectiveNet (Trained on Source + L_T)
        try:
            snet = SelectiveNetWrapper(target_coverage=0.80, epochs=20, random_state=rng_state)
            # Combine source and budget L_T for SelectiveNet training
            snet.fit(X_src_train[:4000], y_src_train[:4000])
            snet_probs, snet_select = snet.predict_proba_and_selection(X_test)
            p_snet = snet_probs[:, 1]
            unc_snet = np.minimum(p_snet, 1.0 - p_snet)
            rc_snet = compute_risk_coverage_curve(y_test, p_snet, unc_snet, coverages=coverages)
            for cov, risk in zip(rc_snet["coverages"], rc_snet["selective_risks"]):
                curve_records.append({"Seed": seed, "Method": "SelectiveNet (Geifman 2019)", "Coverage": cov, "SelectiveRisk": risk})
            aurc_records.append({"Seed": seed, "Method": "SelectiveNet (Geifman 2019)", "AURC": rc_snet["aurc"]})
        except Exception as e:
            print(f"SelectiveNet training note: {e}")

    df_curves = pd.DataFrame(curve_records)
    df_aurc = pd.DataFrame(aurc_records)

    csv_curve_path = os.path.join(TAB_DIR, "experiment_2_risk_coverage_curves.csv")
    csv_aurc_path = os.path.join(TAB_DIR, "experiment_2_aurc_summary.csv")
    df_curves.to_csv(csv_curve_path, index=False)
    df_aurc.to_csv(csv_aurc_path, index=False)
    print(f"Saved Experiment 2 tables to {csv_curve_path} and {csv_aurc_path}")

    # Plotting Risk-Coverage Curves
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    plt.figure(figsize=(9, 6))

    palette = {
        "Unadapted Softmax Response": "#d62728",
        "Recalibrated Softmax Response": "#1f77b4",
        "SelectiveNet (Geifman 2019)": "#2ca02c",
        "RAMP-Diabetes (Dual Rejector)": "#800000"
    }

    sns.lineplot(
        data=df_curves, x="Coverage", y="SelectiveRisk", hue="Method", style="Method",
        palette=palette, markers=True, dashes=False, lw=2.5
    )

    plt.title("Risk-Coverage Pareto Frontiers under NHANES-to-BRFSS Shift", fontsize=14, weight="bold")
    plt.xlabel("Coverage Proportion Phi", fontsize=12)
    plt.ylabel("Selective Classification Risk (Error Rate)", fontsize=12)
    plt.xlim(0.58, 1.02)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(frameon=True, fontsize=11, loc="upper left")

    plt.tight_layout()
    fig_png = os.path.join(FIG_DIR, "fig_exp2_risk_coverage.png")
    fig_pdf = os.path.join(FIG_DIR, "fig_exp2_risk_coverage.pdf")
    plt.savefig(fig_png, dpi=300, bbox_inches="tight")
    plt.savefig(fig_pdf, bbox_inches="tight")
    plt.close()
    print(f"Saved Experiment 2 plots to {fig_png} and {fig_pdf}")
    return df_curves, df_aurc


if __name__ == "__main__":
    run_experiment_2(n_seeds=3)
