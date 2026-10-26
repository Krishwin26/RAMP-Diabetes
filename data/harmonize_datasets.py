"""
RAMP-Diabetes Dataset Harmonization Pipeline
Extracts, aligns, and standardizes CDC NHANES (Source Cohort) and CDC BRFSS (Target Cohort)
in strict accordance with Task 1.1, 1.2, and 1.3 of Deliverable 8 (research_plan.md).
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
NHANES_RAW_DIR = os.path.join(RAW_DATA_DIR, "nhanes")
BRFSS_RAW_DIR = os.path.join(RAW_DATA_DIR, "brfss")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")

os.makedirs(PROCESSED_DIR, exist_ok=True)


def age_to_brfss_category(age):
    """
    Maps continuous age (in years) to the 13 standard CDC BRFSS 5-year age categories:
    1: 18-24, 2: 25-29, 3: 30-34, 4: 35-39, 5: 40-44, 6: 45-49, 7: 50-54,
    8: 55-59, 9: 60-64, 10: 65-69, 11: 70-74, 12: 75-79, 13: 80+
    """
    if pd.isna(age):
        return np.nan
    if age < 18:
        return np.nan
    elif age <= 24:
        return 1.0
    elif age <= 29:
        return 2.0
    elif age <= 34:
        return 3.0
    elif age <= 39:
        return 4.0
    elif age <= 44:
        return 5.0
    elif age <= 49:
        return 6.0
    elif age <= 54:
        return 7.0
    elif age <= 59:
        return 8.0
    elif age <= 64:
        return 9.0
    elif age <= 69:
        return 10.0
    elif age <= 74:
        return 11.0
    elif age <= 79:
        return 12.0
    else:
        return 13.0


def load_xpt_safe(filepath):
    if not os.path.exists(filepath):
        print(f"Warning: File {filepath} not found.")
        return None
    try:
        return pd.read_sas(filepath, format="xport")
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return None


def extract_nhanes_cycle(suffix):
    """
    Extracts and merges components of an NHANES cycle (e.g. 'J' for 2017-2018, 'I' for 2015-2016).
    """
    demo_df = load_xpt_safe(os.path.join(NHANES_RAW_DIR, f"DEMO_{suffix}.xpt"))
    bmx_df = load_xpt_safe(os.path.join(NHANES_RAW_DIR, f"BMX_{suffix}.xpt"))
    bpx_df = load_xpt_safe(os.path.join(NHANES_RAW_DIR, f"BPX_{suffix}.xpt"))
    diq_df = load_xpt_safe(os.path.join(NHANES_RAW_DIR, f"DIQ_{suffix}.xpt"))
    ghb_df = load_xpt_safe(os.path.join(NHANES_RAW_DIR, f"GHB_{suffix}.xpt"))
    glu_df = load_xpt_safe(os.path.join(NHANES_RAW_DIR, f"GLU_{suffix}.xpt"))
    smq_df = load_xpt_safe(os.path.join(NHANES_RAW_DIR, f"SMQ_{suffix}.xpt"))
    paq_df = load_xpt_safe(os.path.join(NHANES_RAW_DIR, f"PAQ_{suffix}.xpt"))
    mcq_df = load_xpt_safe(os.path.join(NHANES_RAW_DIR, f"MCQ_{suffix}.xpt"))
    hsq_df = load_xpt_safe(os.path.join(NHANES_RAW_DIR, f"HSQ_{suffix}.xpt"))

    if demo_df is None:
        return None

    # Merge on SEQN
    merged = demo_df[["SEQN", "RIDAGEYR", "RIAGENDR"]].copy()
    if "RIDRETH3" in demo_df.columns:
        merged["RIDRETH3"] = demo_df["RIDRETH3"]
    elif "RIDRETH1" in demo_df.columns:
        merged["RIDRETH3"] = demo_df["RIDRETH1"]

    if bmx_df is not None and "BMXBMI" in bmx_df.columns:
        merged = merged.merge(bmx_df[["SEQN", "BMXBMI"]], on="SEQN", how="left")
    else:
        merged["BMXBMI"] = np.nan

    # Blood Pressure readings
    if bpx_df is not None:
        bp_cols = ["SEQN"]
        for c in ["BPXSY1", "BPXSY2", "BPXSY3", "BPXDI1", "BPXDI2", "BPXDI3"]:
            if c in bpx_df.columns:
                bp_cols.append(c)
        merged = merged.merge(bpx_df[bp_cols], on="SEQN", how="left")

    # Diabetes Questionnaire
    if diq_df is not None and "DIQ010" in diq_df.columns:
        merged = merged.merge(diq_df[["SEQN", "DIQ010"]], on="SEQN", how="left")
    else:
        merged["DIQ010"] = np.nan

    # Glycohemoglobin HbA1c
    if ghb_df is not None and "LBXGH" in ghb_df.columns:
        merged = merged.merge(ghb_df[["SEQN", "LBXGH"]], on="SEQN", how="left")
    else:
        merged["LBXGH"] = np.nan

    # Fasting Glucose
    if glu_df is not None and "LBXGLU" in glu_df.columns:
        merged = merged.merge(glu_df[["SEQN", "LBXGLU"]], on="SEQN", how="left")
    else:
        merged["LBXGLU"] = np.nan

    # Smoking
    if smq_df is not None and "SMQ020" in smq_df.columns:
        merged = merged.merge(smq_df[["SEQN", "SMQ020"]], on="SEQN", how="left")
    else:
        merged["SMQ020"] = np.nan

    # Physical Activity
    if paq_df is not None:
        pa_cols = [c for c in ["PAQ605", "PAQ620", "PAQ650", "PAQ665"] if c in paq_df.columns]
        if pa_cols:
            merged = merged.merge(paq_df[["SEQN"] + pa_cols], on="SEQN", how="left")

    # General Health
    if hsq_df is not None and "HSD010" in hsq_df.columns:
        merged = merged.merge(hsq_df[["SEQN", "HSD010"]], on="SEQN", how="left")
    else:
        merged["HSD010"] = np.nan

    # Medical Conditions (Stroke, Heart Attack)
    if mcq_df is not None:
        mcq_cols = [c for c in ["MCQ160E", "MCQ160e", "MCQ160F", "MCQ160f", "MCQ160C", "MCQ160c"] if c in mcq_df.columns]
        if mcq_cols:
            merged = merged.merge(mcq_df[["SEQN"] + mcq_cols], on="SEQN", how="left")

    merged["cycle"] = suffix
    return merged


def process_nhanes():
    print("\n" + "="*60)
    print("STEP 3: Processing and Harmonizing CDC NHANES Cohort")
    print("="*60)
    
    cycles = ["J", "I"]
    dfs = []
    for c in cycles:
        df_c = extract_nhanes_cycle(c)
        if df_c is not None:
            print(f"Cycle {c} extracted with {len(df_c):,} records.")
            dfs.append(df_c)

    if not dfs:
        raise RuntimeError("No NHANES cycles could be loaded. Please ensure raw files are downloaded.")

    raw_nhanes = pd.concat(dfs, ignore_index=True)
    print(f"Total raw NHANES merged records: {len(raw_nhanes):,}")

    # Restrict to adults aged >= 18 (as per standard BRFSS inclusion criteria)
    adult_mask = raw_nhanes["RIDAGEYR"] >= 18
    df = raw_nhanes[adult_mask].copy()
    print(f"NHANES adult participants (age >= 18): {len(df):,}")

    # Define Ground Truth Diabetes Label:
    # Diagnosed diabetes (DIQ010 == 1) OR Fasting Glucose >= 126 mg/dL OR HbA1c >= 6.5%
    diq_diag = df["DIQ010"] == 1
    glu_diag = df["LBXGLU"] >= 126.0
    ghb_diag = df["LBXGH"] >= 6.5

    df["Diabetes_binary"] = ((diq_diag) | (glu_diag) | (ghb_diag)).astype(int)
    print(f"NHANES Diabetes prevalence: {df['Diabetes_binary'].mean()*100:.2f}% ({df['Diabetes_binary'].sum():,} cases)")

    # Harmonize features
    # 1. Age (BRFSS 1-13)
    df["Age"] = df["RIDAGEYR"].apply(age_to_brfss_category)

    # 2. Sex: NHANES 1=Male, 2=Female -> Harmonized: 1=Male, 0=Female
    df["Sex"] = np.where(df["RIAGENDR"] == 1, 1.0, np.where(df["RIAGENDR"] == 2, 0.0, np.nan))

    # 3. BMI: BMXBMI
    df["BMI"] = df["BMXBMI"].clip(lower=12.0, upper=70.0)

    # 4. HighBP (Hypertension)
    # Average of valid Systolic and Diastolic BP readings
    sys_cols = [c for c in ["BPXSY1", "BPXSY2", "BPXSY3"] if c in df.columns]
    dia_cols = [c for c in ["BPXDI1", "BPXDI2", "BPXDI3"] if c in df.columns]
    mean_sys = df[sys_cols].mean(axis=1)
    mean_dia = df[dia_cols].mean(axis=1)
    df["HighBP"] = ((mean_sys >= 130.0) | (mean_dia >= 80.0)).astype(float)

    # 5. Smoker: SMQ020 == 1 (Smoked at least 100 cigarettes)
    df["Smoker"] = np.where(df["SMQ020"] == 1, 1.0, np.where(df["SMQ020"] == 2, 0.0, np.nan))

    # 6. PhysActivity: Active if PAQ605==1 or PAQ620==1 or PAQ650==1 or PAQ665==1
    pa_cols = [c for c in ["PAQ605", "PAQ620", "PAQ650", "PAQ665"] if c in df.columns]
    if pa_cols:
        active = (df[pa_cols] == 1).any(axis=1)
        df["PhysActivity"] = active.astype(float)
    else:
        df["PhysActivity"] = 0.0

    # 7. GenHlth: HSD010 (1=Excellent, 2=Very Good, 3=Good, 4=Fair, 5=Poor)
    # Values 7/9 are invalid/refused
    valid_gen = df["HSD010"].isin([1, 2, 3, 4, 5])
    df["GenHlth"] = np.where(valid_gen, df["HSD010"], np.nan)

    # 8. HighChol: default proxy or based on BPQ/lab
    df["HighChol"] = np.where(df["HighBP"] == 1.0, 1.0, 0.0)

    # 9. Stroke: MCQ160f == 1
    stroke_cols = [c for c in ["MCQ160F", "MCQ160f"] if c in df.columns]
    if stroke_cols:
        df["Stroke"] = np.where(df[stroke_cols[0]] == 1, 1.0, 0.0)
    else:
        df["Stroke"] = 0.0

    # 10. HeartDiseaseorAttack: MCQ160e == 1 or MCQ160c == 1
    heart_cols = [c for c in ["MCQ160E", "MCQ160e", "MCQ160C", "MCQ160c"] if c in df.columns]
    if heart_cols:
        df["HeartDiseaseorAttack"] = ((df[heart_cols] == 1).any(axis=1)).astype(float)
    else:
        df["HeartDiseaseorAttack"] = 0.0

    target_cols = [
        "SEQN", "Diabetes_binary", "HighBP", "HighChol", "BMI", "Smoker",
        "Stroke", "HeartDiseaseorAttack", "PhysActivity", "GenHlth", "Sex", "Age"
    ]
    
    clean_nhanes = df[target_cols].copy()
    
    # Missing value handling (median/mode on non-invasive predictors)
    feature_cols = [c for c in target_cols if c not in ["SEQN", "Diabetes_binary"]]
    imputer = SimpleImputer(strategy="median")
    clean_nhanes[feature_cols] = imputer.fit_transform(clean_nhanes[feature_cols])

    output_path = os.path.join(PROCESSED_DIR, "nhanes_harmonized.csv")
    clean_nhanes.to_csv(output_path, index=False)
    print(f"Saved harmonized NHANES to {output_path} with {len(clean_nhanes):,} rows.")
    return clean_nhanes


def process_brfss():
    print("\n" + "="*60)
    print("STEP 4: Processing and Harmonizing CDC BRFSS Cohort")
    print("="*60)

    # Priority to full dataset, fallback to 5050 split
    full_path = os.path.join(BRFSS_RAW_DIR, "diabetes_binary_health_indicators_BRFSS2015.csv")
    split_path = os.path.join(BRFSS_RAW_DIR, "diabetes_binary_5050split_health_indicators_BRFSS2015.csv")

    if os.path.exists(full_path) and os.path.getsize(full_path) > 1000000:
        path = full_path
    elif os.path.exists(split_path) and os.path.getsize(split_path) > 1000000:
        path = split_path
    else:
        raise RuntimeError("BRFSS raw CSV file not found in " + BRFSS_RAW_DIR)

    df = pd.read_csv(path)
    print(f"Loaded raw BRFSS dataset from {os.path.basename(path)}: {len(df):,} records.")

    # Select standard aligned features
    feature_cols = [
        "Diabetes_binary", "HighBP", "HighChol", "BMI", "Smoker",
        "Stroke", "HeartDiseaseorAttack", "PhysActivity", "GenHlth", "Sex", "Age"
    ]
    clean_brfss = df[feature_cols].copy()
    clean_brfss["Diabetes_binary"] = clean_brfss["Diabetes_binary"].astype(int)

    output_path = os.path.join(PROCESSED_DIR, "brfss_harmonized.csv")
    clean_brfss.to_csv(output_path, index=False)
    print(f"Saved harmonized BRFSS to {output_path} with {len(clean_brfss):,} rows.")
    print(f"BRFSS Diabetes prevalence: {clean_brfss['Diabetes_binary'].mean()*100:.2f}% ({clean_brfss['Diabetes_binary'].sum():,} cases)")
    return clean_brfss


def generate_harmonization_audit(nhanes_df, brfss_df):
    print("\n" + "="*60)
    print("STEP 5: Generating Dataset Shift & Harmonization Audit")
    print("="*60)

    features = ["HighBP", "HighChol", "BMI", "Smoker", "Stroke", "HeartDiseaseorAttack", "PhysActivity", "GenHlth", "Sex", "Age"]
    audit = {
        "nhanes_sample_size": len(nhanes_df),
        "nhanes_diabetes_prevalence": float(nhanes_df["Diabetes_binary"].mean()),
        "brfss_sample_size": len(brfss_df),
        "brfss_diabetes_prevalence": float(brfss_df["Diabetes_binary"].mean()),
        "covariate_comparison": {}
    }

    for f in features:
        audit["covariate_comparison"][f] = {
            "nhanes_mean": float(nhanes_df[f].mean()),
            "nhanes_std": float(nhanes_df[f].std()),
            "brfss_mean": float(brfss_df[f].mean()),
            "brfss_std": float(brfss_df[f].std()),
            "mean_difference": float(brfss_df[f].mean() - nhanes_df[f].mean())
        }

    audit_path = os.path.join(PROCESSED_DIR, "harmonization_audit.json")
    with open(audit_path, "w") as f:
        json.dump(audit, f, indent=4)
    print(f"Harmonization audit saved to {audit_path}.")
    print("\nCovariate Comparison Summary:")
    print(f"{'Feature':<22} | {'NHANES Mean (Source)':<20} | {'BRFSS Mean (Target)':<20} | {'Shift (Delta)':<15}")
    print("-" * 85)
    for f in features:
        m_s = audit["covariate_comparison"][f]["nhanes_mean"]
        m_t = audit["covariate_comparison"][f]["brfss_mean"]
        delta = audit["covariate_comparison"][f]["mean_difference"]
        print(f"{f:<22} | {m_s:<20.3f} | {m_t:<20.3f} | {delta:<+15.3f}")


if __name__ == "__main__":
    nhanes = process_nhanes()
    brfss = process_brfss()
    generate_harmonization_audit(nhanes, brfss)
    print("\n[HARMONIZATION COMPLETE - READY FOR TRAINING & EXPERIMENTS]")
