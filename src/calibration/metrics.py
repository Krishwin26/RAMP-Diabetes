"""
Calibration Metrics for Clinical Risk Prediction Models
Implements:
- Expected Calibration Error (ECE, Guo et al. 2017)
- Adaptive Calibration Error (ACE, Nixon et al. 2019)
- Brier Score & Murphy's Decomposition (Reliability, Resolution, Uncertainty)
- Logistic Calibration Intercept (alpha) & Slope (beta) (Van Calster et al. 2016, Steyerberg et al. 2004)
"""

import numpy as np
import statsmodels.api as sm
from scipy.special import logit, expit


def compute_ece(y_true, y_prob, n_bins=10):
    """
    Computes Expected Calibration Error (ECE) using equal-width binning.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float).clip(1e-7, 1 - 1e-7)
    
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.digitize(y_prob, bin_edges[1:-1])  # 0 to n_bins - 1
    
    ece = 0.0
    total_samples = len(y_true)
    
    for i in range(n_bins):
        mask = bin_indices == i
        bin_count = np.sum(mask)
        if bin_count > 0:
            bin_acc = np.mean(y_true[mask])
            bin_conf = np.mean(y_prob[mask])
            ece += (bin_count / total_samples) * np.abs(bin_acc - bin_conf)
            
    return float(ece)


def compute_ace(y_true, y_prob, n_bins=10):
    """
    Computes Adaptive Calibration Error (ACE) using equal-mass (quantile) binning.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float).clip(1e-7, 1 - 1e-7)
    
    # Quantile bin edges
    quantiles = np.linspace(0.0, 100.0, n_bins + 1)
    bin_edges = np.percentile(y_prob, quantiles)
    bin_edges[-1] += 1e-5
    
    ace = 0.0
    valid_bins = 0
    
    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i+1]
        if i == n_bins - 1:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob >= low) & (y_prob < high)
            
        bin_count = np.sum(mask)
        if bin_count > 0:
            bin_acc = np.mean(y_true[mask])
            bin_conf = np.mean(y_prob[mask])
            ace += np.abs(bin_acc - bin_conf)
            valid_bins += 1
            
    return float(ace / max(valid_bins, 1))


def compute_calibration_intercept_and_slope(y_true, y_prob):
    """
    Fits logistic recalibration model:
    logit(P(Y=1)) = alpha + beta * logit(p_hat)
    Perfect weak calibration: alpha = 0, beta = 1.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float).clip(1e-6, 1 - 1e-6)
    
    logits = logit(y_prob)
    X = sm.add_constant(logits)
    
    try:
        model = sm.Logit(y_true, X)
        result = model.fit(disp=False, maxiter=100)
        alpha, beta = result.params[0], result.params[1]
        return float(alpha), float(beta)
    except Exception:
        # Fallback using scikit-learn LogisticRegression
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(penalty=None, solver="lbfgs")
        lr.fit(logits.reshape(-1, 1), y_true)
        return float(lr.intercept_[0]), float(lr.coef_[0][0])


def compute_brier_decomposition(y_true, y_prob, n_bins=10):
    """
    Computes Brier Score and Murphy's decomposition:
    Brier = Reliability - Resolution + Uncertainty
    where:
    - Uncertainty = p_bar * (1 - p_bar)
    - Reliability = sum (n_k / N) * (p_k_bar - y_k_bar)^2
    - Resolution = sum (n_k / N) * (y_k_bar - p_bar)^2
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    
    brier_score = float(np.mean((y_prob - y_true) ** 2))
    p_bar = np.mean(y_true)
    uncertainty = float(p_bar * (1.0 - p_bar))
    
    # Equal-width bins
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.digitize(y_prob, bin_edges[1:-1])
    
    reliability = 0.0
    resolution = 0.0
    total_samples = len(y_true)
    
    for i in range(n_bins):
        mask = bin_indices == i
        n_k = np.sum(mask)
        if n_k > 0:
            y_k_bar = np.mean(y_true[mask])
            p_k_bar = np.mean(y_prob[mask])
            weight = n_k / total_samples
            reliability += weight * ((p_k_bar - y_k_bar) ** 2)
            resolution += weight * ((y_k_bar - p_bar) ** 2)
            
    return {
        "brier_score": brier_score,
        "reliability": float(reliability),
        "resolution": float(resolution),
        "uncertainty": uncertainty
    }


def compute_all_calibration_metrics(y_true, y_prob, n_bins=10):
    """
    Comprehensive calibration evaluation suite returning all metrics in a dictionary.
    """
    ece = compute_ece(y_true, y_prob, n_bins=n_bins)
    ace = compute_ace(y_true, y_prob, n_bins=n_bins)
    alpha, beta = compute_calibration_intercept_and_slope(y_true, y_prob)
    decomp = compute_brier_decomposition(y_true, y_prob, n_bins=n_bins)
    
    return {
        "ece": ece,
        "ace": ace,
        "calibration_intercept": alpha,
        "calibration_slope": beta,
        "brier_score": decomp["brier_score"],
        "brier_reliability": decomp["reliability"],
        "brier_resolution": decomp["resolution"],
        "brier_uncertainty": decomp["uncertainty"]
    }
