"""
Experiment 5: Comprehensive Component Ablation Study
Systematically isolates each algorithmic contribution:
1. Full RAMP-Diabetes System
2. Ablation A: Uniform Random Querying (replaces Informative-Representative Active Querying)
3. Ablation B: Forced Adaptation a2 (ignores minimal complexity parsimonious selection)
4. Ablation C: Ambiguity Rejection Only (tau_nov = inf)
5. Ablation D: Novelty Rejection Only (tau_amb = 1.0)
6. Ablation E: No Reject Option (Standard 100% Coverage Deployment)
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

from src.models.base_models import get_base_model
from src.active_learning.acquisition import UniformRandomSampler
from src.calibration.recalibration import PlattRecalibrator
from src.calibration.metrics import compute_all_calibration_metrics
from src.pipeline.ramp_diabetes import RAMPDiabetesPipeline, ResidualTreeStacker

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
TAB_DIR = os.path.join(RESULTS_DIR, "tables")


def run_experiment_5(n_seeds=3, budget=100):
    print("\n" + "="*70)
    print("RUNNING EXPERIMENT 5: Full Component Ablation Study")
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

    ablation_records = []

    for seed in range(n_seeds):
        rng_state = seed * 10 + 42
        print(f"\n--- Running Seed {seed+1}/{n_seeds} (random_state={rng_state}) ---")

        X_src_train, _, y_src_train, _ = train_test_split(
            X_source, y_source, test_size=0.20, random_state=rng_state, stratify=y_source
        )
        X_pool, X_test, y_pool, y_test = train_test_split(
            X_target_all[:30000], y_target_all[:30000], test_size=10000, random_state=rng_state, stratify=y_target_all[:30000]
        )

        base_xgb = get_base_model("xgboost", random_state=rng_state).fit(X_src_train, y_src_train)

        # 1. Full RAMP-Diabetes
        ramp_full = RAMPDiabetesPipeline(base_model_type="xgboost", budget=budget, risk_ceiling=0.15, random_state=rng_state)
        ramp_full.f_base = base_xgb
        ramp_full.adapt_target(X_pool, y_pool)
        p_full, sel_full, _ = ramp_full.predict_selective(X_test)
        cov_full = np.mean(sel_full)
        risk_full = np.mean((p_full[sel_full == 1] >= 0.5) != y_test[sel_full == 1])
        m_full = compute_all_calibration_metrics(y_test[sel_full == 1], p_full[sel_full == 1])

        ablation_records.append({
            "Seed": seed,
            "Configuration": "Full RAMP-Diabetes",
            "Coverage": cov_full,
            "SelectiveRisk": risk_full,
            "ECE": m_full["ece"],
            "ACE": m_full["ace"],
            "Brier": m_full["brier_score"]
        })

        # 2. Ablation A: Uniform Random Querying
        p_pool_base = base_xgb.predict_proba(X_pool)[:, 1]
        rand_idx = UniformRandomSampler(random_state=rng_state).select_queries(X_pool, p_pool_base, budget)
        recal_rand = PlattRecalibrator(lambda_shrink=0.1).fit(p_pool_base[rand_idx], y_pool[rand_idx])
        p_rand = recal_rand.predict_proba(base_xgb.predict_proba(X_test)[:, 1])
        # Dual rejector calibrated on random queries
        rej_rand = ramp_full.rejector
        sel_rand = rej_rand.predict_selection(X_test, p_rand)
        cov_rand = np.mean(sel_rand)
        risk_rand = np.mean((p_rand[sel_rand == 1] >= 0.5) != y_test[sel_rand == 1])
        m_rand = compute_all_calibration_metrics(y_test[sel_rand == 1], p_rand[sel_rand == 1])

        ablation_records.append({
            "Seed": seed,
            "Configuration": "w/o Active Querying (Random)",
            "Coverage": cov_rand,
            "SelectiveRisk": risk_rand,
            "ECE": m_rand["ece"],
            "ACE": m_rand["ace"],
            "Brier": m_rand["brier_score"]
        })

        # 3. Ablation B: Forced Adaptation a2 (No Parsimonious Selection)
        selected_idx_full = ramp_full.sampler.select_queries(X_pool, p_pool_base, budget)
        adapt_forced = ResidualTreeStacker(recal_rand, random_state=rng_state).fit(
            X_pool[selected_idx_full], y_pool[selected_idx_full], p_pool_base[selected_idx_full]
        )
        p_forced = adapt_forced.predict_proba(X_test, base_xgb.predict_proba(X_test)[:, 1])
        sel_forced = rej_rand.predict_selection(X_test, p_forced)
        cov_forced = np.mean(sel_forced)
        risk_forced = np.mean((p_forced[sel_forced == 1] >= 0.5) != y_test[sel_forced == 1])
        m_forced = compute_all_calibration_metrics(y_test[sel_forced == 1], p_forced[sel_forced == 1])

        ablation_records.append({
            "Seed": seed,
            "Configuration": "w/o Parsimony (Forced Adapt)",
            "Coverage": cov_forced,
            "SelectiveRisk": risk_forced,
            "ECE": m_forced["ece"],
            "ACE": m_forced["ace"],
            "Brier": m_forced["brier_score"]
        })

        # 4. Ablation C: Ambiguity Rejection Only (no novelty rejector)
        u_amb = rej_rand.compute_ambiguity(p_full)
        sel_amb = (u_amb <= rej_rand.tau_amb).astype(int)
        cov_amb = np.mean(sel_amb)
        risk_amb = np.mean((p_full[sel_amb == 1] >= 0.5) != y_test[sel_amb == 1])
        m_amb = compute_all_calibration_metrics(y_test[sel_amb == 1], p_full[sel_amb == 1])

        ablation_records.append({
            "Seed": seed,
            "Configuration": "w/o Novelty Rejection (Ambiguity Only)",
            "Coverage": cov_amb,
            "SelectiveRisk": risk_amb,
            "ECE": m_amb["ece"],
            "ACE": m_amb["ace"],
            "Brier": m_amb["brier_score"]
        })

        # 5. Ablation D: Novelty Rejection Only (no ambiguity rejector)
        u_nov = rej_rand.compute_novelty(X_test)
        sel_nov = (u_nov <= rej_rand.tau_nov).astype(int)
        cov_nov = np.mean(sel_nov)
        risk_nov = np.mean((p_full[sel_nov == 1] >= 0.5) != y_test[sel_nov == 1])
        m_nov = compute_all_calibration_metrics(y_test[sel_nov == 1], p_full[sel_nov == 1])

        ablation_records.append({
            "Seed": seed,
            "Configuration": "w/o Ambiguity Rejection (Novelty Only)",
            "Coverage": cov_nov,
            "SelectiveRisk": risk_nov,
            "ECE": m_nov["ece"],
            "ACE": m_nov["ace"],
            "Brier": m_nov["brier_score"]
        })

        # 6. Ablation E: Zero Rejection (100% Coverage Deployment)
        cov_zero = 1.0
        risk_zero = np.mean((p_full >= 0.5) != y_test)
        m_zero = compute_all_calibration_metrics(y_test, p_full)

        ablation_records.append({
            "Seed": seed,
            "Configuration": "w/o Reject Option (100% Coverage)",
            "Coverage": cov_zero,
            "SelectiveRisk": risk_zero,
            "ECE": m_zero["ece"],
            "ACE": m_zero["ace"],
            "Brier": m_zero["brier_score"]
        })

    df_abl = pd.DataFrame(ablation_records)
    csv_path = os.path.join(TAB_DIR, "experiment_5_ablation_results.csv")
    df_abl.to_csv(csv_path, index=False)
    print(f"Saved Experiment 5 ablation table to {csv_path}")

    # Summary grouped table
    summary_df = df_abl.groupby("Configuration").agg({
        "Coverage": ["mean", "std"],
        "SelectiveRisk": ["mean", "std"],
        "ECE": ["mean", "std"],
        "Brier": ["mean", "std"]
    })
    print("\nAblation Study Summary:")
    print(summary_df.to_string())

    # Plotting Ablation Comparison
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Bar 1: Selective Risk
    sns.barplot(data=df_abl, x="Configuration", y="SelectiveRisk", palette="Reds_r", ax=axes[0])
    axes[0].set_title("(a) Selective Classification Risk Across Ablations", fontsize=13, weight="bold")
    axes[0].set_ylabel("Selective Risk (Lower is Better)", fontsize=11)
    axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=30, ha="right", fontsize=9.5)

    # Bar 2: Expected Calibration Error (ECE)
    sns.barplot(data=df_abl, x="Configuration", y="ECE", palette="Blues_r", ax=axes[1])
    axes[1].set_title("(b) Calibration Error Across Ablations", fontsize=13, weight="bold")
    axes[1].set_ylabel("Expected Calibration Error (ECE)", fontsize=11)
    axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=30, ha="right", fontsize=9.5)

    plt.tight_layout()
    fig_png = os.path.join(FIG_DIR, "fig_exp5_ablations.png")
    fig_pdf = os.path.join(FIG_DIR, "fig_exp5_ablations.pdf")
    plt.savefig(fig_png, dpi=300, bbox_inches="tight")
    plt.savefig(fig_pdf, bbox_inches="tight")
    plt.close()
    print(f"Saved Experiment 5 figures to {fig_png} and {fig_pdf}")
    return df_abl


if __name__ == "__main__":
    run_experiment_5(n_seeds=3)
