"""
Experiment 4: Subpopulation Disparity & Algorithmic Fairness Auditing
Audits:
- Elderly (Age >= 60, BRFSS bracket >= 9) vs. Younger (Age < 60)
- Sex Disparities (Male vs. Female)
Calculates:
- Subgroup AUROC & Worst-Group AUROC
- Demographic Parity Difference (DPD)
- Equalized Odds Difference (EOD)
- Subgroup Calibration Slope (beta)
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

from src.models.base_models import get_base_model
from src.evaluation.metrics import compute_fairness_audit, compute_comprehensive_metrics
from src.pipeline.ramp_diabetes import RAMPDiabetesPipeline

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
TAB_DIR = os.path.join(RESULTS_DIR, "tables")


def run_experiment_4(seed=42):
    print("\n" + "="*70)
    print("RUNNING EXPERIMENT 4: Subpopulation & Fairness Auditing")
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

    # Train source model
    X_src_train, _, y_src_train, _ = train_test_split(
        X_source, y_source, test_size=0.20, random_state=seed, stratify=y_source
    )
    base_xgb = get_base_model("xgboost", random_state=seed).fit(X_src_train, y_src_train)

    # Sequestered target test split
    df_target_test = brfss_df.iloc[:20000].copy()
    X_test = df_target_test[feature_cols].values
    y_test = df_target_test[target_col].values

    # Age binary group: Elderly (Age >= 9 => age >= 60) vs Younger (Age < 9)
    age_group = (df_target_test["Age"] >= 9.0).astype(int).values  # 1 = Elderly, 0 = Younger
    sex_group = df_target_test["Sex"].astype(int).values            # 1 = Male, 0 = Female

    # Adapt via RAMP-Diabetes
    X_pool = brfss_df.iloc[20000:40000][feature_cols].values
    y_pool = brfss_df.iloc[20000:40000][target_col].values
    ramp = RAMPDiabetesPipeline(base_model_type="xgboost", budget=100, random_state=seed)
    ramp.f_base = base_xgb
    ramp.adapt_target(X_pool, y_pool)

    # Predictions
    p_unadapted = base_xgb.predict_proba(X_test)[:, 1]
    p_ramp = ramp.predict_probabilities(X_test)

    # Fairness Audits
    fair_age_unadapted = compute_fairness_audit(y_test, p_unadapted, age_group)
    fair_age_ramp = compute_fairness_audit(y_test, p_ramp, age_group)

    fair_sex_unadapted = compute_fairness_audit(y_test, p_unadapted, sex_group)
    fair_sex_ramp = compute_fairness_audit(y_test, p_ramp, sex_group)

    audit_summary = [
        {
            "Attribute": "Age (Elderly >=60 vs <60)",
            "Model": "Unadapted Source (XGBoost)",
            "Worst-Group AUROC": fair_age_unadapted["worst_group_auroc"],
            "Demographic Parity Diff": fair_age_unadapted["demographic_parity_difference"],
            "Equalized Odds Diff": fair_age_unadapted["equalized_odds_difference"],
            "Younger AUROC": fair_age_unadapted["subgroups"]["group_0"]["auroc"],
            "Elderly AUROC": fair_age_unadapted["subgroups"]["group_1"]["auroc"],
            "Elderly CalibSlope": fair_age_unadapted["subgroups"]["group_1"]["calibration_slope"]
        },
        {
            "Attribute": "Age (Elderly >=60 vs <60)",
            "Model": "RAMP-Diabetes (Proposed)",
            "Worst-Group AUROC": fair_age_ramp["worst_group_auroc"],
            "Demographic Parity Diff": fair_age_ramp["demographic_parity_difference"],
            "Equalized Odds Diff": fair_age_ramp["equalized_odds_difference"],
            "Younger AUROC": fair_age_ramp["subgroups"]["group_0"]["auroc"],
            "Elderly AUROC": fair_age_ramp["subgroups"]["group_1"]["auroc"],
            "Elderly CalibSlope": fair_age_ramp["subgroups"]["group_1"]["calibration_slope"]
        },
        {
            "Attribute": "Sex (Male vs Female)",
            "Model": "Unadapted Source (XGBoost)",
            "Worst-Group AUROC": fair_sex_unadapted["worst_group_auroc"],
            "Demographic Parity Diff": fair_sex_unadapted["demographic_parity_difference"],
            "Equalized Odds Diff": fair_sex_unadapted["equalized_odds_difference"],
            "Female AUROC": fair_sex_unadapted["subgroups"]["group_0"]["auroc"],
            "Male AUROC": fair_sex_unadapted["subgroups"]["group_1"]["auroc"],
            "Female CalibSlope": fair_sex_unadapted["subgroups"]["group_0"]["calibration_slope"]
        },
        {
            "Attribute": "Sex (Male vs Female)",
            "Model": "RAMP-Diabetes (Proposed)",
            "Worst-Group AUROC": fair_sex_ramp["worst_group_auroc"],
            "Demographic Parity Diff": fair_sex_ramp["demographic_parity_difference"],
            "Equalized Odds Diff": fair_sex_ramp["equalized_odds_difference"],
            "Female AUROC": fair_sex_ramp["subgroups"]["group_0"]["auroc"],
            "Male AUROC": fair_sex_ramp["subgroups"]["group_1"]["auroc"],
            "Female CalibSlope": fair_sex_ramp["subgroups"]["group_0"]["calibration_slope"]
        }
    ]

    df_fair = pd.DataFrame(audit_summary)
    csv_path = os.path.join(TAB_DIR, "experiment_4_fairness_audit.csv")
    df_fair.to_csv(csv_path, index=False)
    print(f"Saved Experiment 4 fairness audit table to {csv_path}")
    print("\nFairness & Subgroup Auditing Summary:")
    print(df_fair[["Attribute", "Model", "Worst-Group AUROC", "Demographic Parity Diff", "Equalized Odds Diff"]].to_string())

    # Plotting Fairness Disparity Comparison
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Barplot 1: Subgroup AUROC
    bar_data = [
        {"Group": "Younger (<60)", "Model": "Unadapted Source", "AUROC": fair_age_unadapted["subgroups"]["group_0"]["auroc"]},
        {"Group": "Younger (<60)", "Model": "RAMP-Diabetes", "AUROC": fair_age_ramp["subgroups"]["group_0"]["auroc"]},
        {"Group": "Elderly (>=60)", "Model": "Unadapted Source", "AUROC": fair_age_unadapted["subgroups"]["group_1"]["auroc"]},
        {"Group": "Elderly (>=60)", "Model": "RAMP-Diabetes", "AUROC": fair_age_ramp["subgroups"]["group_1"]["auroc"]}
    ]
    df_bar = pd.DataFrame(bar_data)
    sns.barplot(data=df_bar, x="Group", y="AUROC", hue="Model", palette=["#d62728", "#800000"], ax=axes[0])
    axes[0].set_title("(a) Discrimination Parity across Age Subgroups", fontsize=13, weight="bold")
    axes[0].set_ylim(0.5, 0.9)
    axes[0].set_ylabel("Subgroup AUROC", fontsize=11)

    # Barplot 2: Disparity Metrics (DPD and EOD)
    disp_data = [
        {"Metric": "Demographic Parity Diff", "Model": "Unadapted Source", "Value": fair_age_unadapted["demographic_parity_difference"]},
        {"Metric": "Demographic Parity Diff", "Model": "RAMP-Diabetes", "Value": fair_age_ramp["demographic_parity_difference"]},
        {"Metric": "Equalized Odds Diff", "Model": "Unadapted Source", "Value": fair_age_unadapted["equalized_odds_difference"]},
        {"Metric": "Equalized Odds Diff", "Model": "RAMP-Diabetes", "Value": fair_age_ramp["equalized_odds_difference"]}
    ]
    df_disp = pd.DataFrame(disp_data)
    sns.barplot(data=df_disp, x="Metric", y="Value", hue="Model", palette=["#d62728", "#800000"], ax=axes[1])
    axes[1].set_title("(b) Algorithmic Fairness Gap Reduction", fontsize=13, weight="bold")
    axes[1].set_ylabel("Disparity Gap (Lower is Fairer)", fontsize=11)

    plt.tight_layout()
    fig_png = os.path.join(FIG_DIR, "fig_exp4_fairness_audit.png")
    fig_pdf = os.path.join(FIG_DIR, "fig_exp4_fairness_audit.pdf")
    plt.savefig(fig_png, dpi=300, bbox_inches="tight")
    plt.savefig(fig_pdf, bbox_inches="tight")
    plt.close()
    print(f"Saved Experiment 4 figures to {fig_png} and {fig_pdf}")
    return df_fair


if __name__ == "__main__":
    run_experiment_4()
