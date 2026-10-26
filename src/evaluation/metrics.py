"""
RAMP-Diabetes Comprehensive Evaluation & Auditing Suite
Implements:
- Discrimination (AUROC, AUPRC)
- Calibration (ECE, ACE, Brier, Intercept, Slope)
- Subgroup Disparity & Algorithmic Fairness (Demographic Parity, Equalized Odds, Worst-Group AUROC)
- Bootstrap 95% Confidence Intervals (1,000 iterations)
- Paired Wilcoxon Signed-Rank Significance Testing
"""

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from ..calibration.metrics import compute_all_calibration_metrics


def compute_comprehensive_metrics(y_true, probs, threshold=0.5):
    """
    Computes all standard clinical ML metrics.
    """
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=float).clip(1e-7, 1 - 1e-7)
    preds = (probs >= threshold).astype(int)

    auroc = roc_auc_score(y_true, probs) if len(np.unique(y_true)) > 1 else np.nan
    auprc = average_precision_score(y_true, probs) if len(np.unique(y_true)) > 1 else np.nan
    calib = compute_all_calibration_metrics(y_true, probs)

    acc = np.mean(preds == y_true)
    
    # Sensitivity & Specificity
    pos_mask = y_true == 1
    neg_mask = y_true == 0
    sensitivity = np.mean(preds[pos_mask] == 1) if np.sum(pos_mask) > 0 else np.nan
    specificity = np.mean(preds[neg_mask] == 0) if np.sum(neg_mask) > 0 else np.nan

    return {
        "auroc": float(auroc),
        "auprc": float(auprc),
        "accuracy": float(acc),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        **calib
    }


def compute_fairness_audit(y_true, probs, group_indicator, threshold=0.5):
    """
    Computes subgroup performance and algorithmic fairness metrics:
    - Worst-Group AUROC
    - Demographic Parity Difference (DPD)
    - Equalized Odds Difference (EOD)
    """
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=float)
    preds = (probs >= threshold).astype(int)
    groups = np.asarray(group_indicator)

    unique_groups = np.unique(groups)
    group_results = {}

    positive_rates = []
    tprs = []
    fprs = []
    aurocs = []

    for g in unique_groups:
        mask = groups == g
        y_g = y_true[mask]
        p_g = probs[mask]
        pred_g = preds[mask]

        pos_rate = np.mean(pred_g == 1)
        positive_rates.append(pos_rate)

        # TPR and FPR
        pos_m = y_g == 1
        neg_m = y_g == 0
        tpr = np.mean(pred_g[pos_m] == 1) if np.sum(pos_m) > 0 else np.nan
        fpr = np.mean(pred_g[neg_m] == 1) if np.sum(neg_m) > 0 else np.nan
        tprs.append(tpr)
        fprs.append(fpr)

        auc_g = roc_auc_score(y_g, p_g) if len(np.unique(y_g)) > 1 else np.nan
        aurocs.append(auc_g)

        calib_g = compute_all_calibration_metrics(y_g, p_g)
        group_results[f"group_{g}"] = {
            "sample_size": int(np.sum(mask)),
            "auroc": float(auc_g),
            "selection_rate": float(pos_rate),
            "tpr": float(tpr),
            "fpr": float(fpr),
            "ece": float(calib_g["ece"]),
            "calibration_slope": float(calib_g["calibration_slope"])
        }

    # Disparity calculations across groups
    dpd = float(np.max(positive_rates) - np.min(positive_rates))
    valid_tprs = [t for t in tprs if not np.isnan(t)]
    valid_fprs = [f for f in fprs if not np.isnan(f)]
    tpr_diff = np.max(valid_tprs) - np.min(valid_tprs) if valid_tprs else 0.0
    fpr_diff = np.max(valid_fprs) - np.min(valid_fprs) if valid_fprs else 0.0
    eod = float(max(tpr_diff, fpr_diff))
    worst_auroc = float(np.nanmin(aurocs))

    return {
        "demographic_parity_difference": dpd,
        "equalized_odds_difference": eod,
        "worst_group_auroc": worst_auroc,
        "subgroups": group_results
    }


def compute_bootstrap_confidence_interval(metric_fn, y_true, probs, n_bootstraps=1000, alpha=0.05, random_state=42):
    """
    Computes 95% non-parametric bootstrap confidence interval: [low, high].
    """
    rng = np.random.RandomState(random_state)
    N = len(y_true)
    estimates = []

    for _ in range(n_bootstraps):
        idx = rng.choice(N, size=N, replace=True)
        val = metric_fn(y_true[idx], probs[idx])
        if not np.isnan(val):
            estimates.append(val)

    estimates = np.array(estimates)
    low = float(np.percentile(estimates, (alpha / 2.0) * 100.0))
    high = float(np.percentile(estimates, (1.0 - alpha / 2.0) * 100.0))
    mean_val = float(np.mean(estimates))
    return {"mean": mean_val, "ci_lower": low, "ci_upper": high}


def paired_wilcoxon_test(scores_a, scores_b):
    """
    Paired two-sided Wilcoxon signed-rank test.
    """
    diffs = np.array(scores_a) - np.array(scores_b)
    if np.all(diffs == 0):
        return {"statistic": 0.0, "p_value": 1.0}
    stat, p_val = stats.wilcoxon(scores_a, scores_b)
    return {"statistic": float(stat), "p_value": float(p_val)}
