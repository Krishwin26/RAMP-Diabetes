"""
RAMP-Diabetes Selective Prediction & Reject Option Suite
Implements:
- Dual-Gated Rejector (Aleatoric Ambiguity + Epistemic Mahalanobis Novelty)
- Softmax Response Confidence Thresholding (Geifman & El-Yaniv 2017)
- Dual Threshold Calibration under Selective Risk Ceiling (epsilon_target)
- Risk-Coverage (RC) Curve generation and AURC calculation
"""

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler


class DualGatedRejector:
    """
    RAMP-Diabetes Dual-Gated Selective Reject Option:
    Evaluates:
    1. Aleatoric Ambiguity: u_amb(x) = 1 - 2 * |p* - 0.5| in [0, 1]
    2. Epistemic Novelty: u_nov(x) = min_{c in {0,1}} (x - mu_c)^T Sigma^{-1} (x - mu_c)
    Rejection Rule:
    r(x) = (u_amb(x) <= tau_amb) and (u_nov(x) <= tau_nov)
    """
    def __init__(self, tau_amb=1.0, tau_nov=np.inf):
        self.tau_amb = tau_amb
        self.tau_nov = tau_nov
        self.scaler = StandardScaler()
        self.mu_0_ = None
        self.mu_1_ = None
        self.inv_cov_ = None

    def fit_distribution(self, X_target, y_target=None):
        """
        Fits shrinkage covariance and class-conditional centroids on target evidence.
        """
        X_target = np.asarray(X_target, dtype=float)
        X_scaled = self.scaler.fit_transform(X_target)
        
        # Shrinkage covariance estimation (Ledoit-Wolf)
        lw = LedoitWolf().fit(X_scaled)
        self.inv_cov_ = np.linalg.pinv(lw.covariance_)

        if y_target is not None and len(np.unique(y_target)) > 1:
            y_target = np.asarray(y_target, dtype=int)
            self.mu_0_ = np.mean(X_scaled[y_target == 0], axis=0)
            self.mu_1_ = np.mean(X_scaled[y_target == 1], axis=0)
        else:
            overall_mu = np.mean(X_scaled, axis=0)
            self.mu_0_ = overall_mu
            self.mu_1_ = overall_mu
            
        return self

    def compute_ambiguity(self, probs):
        """u_amb(x) = 1 - 2 * |p - 0.5|"""
        probs = np.asarray(probs, dtype=float)
        return 1.0 - 2.0 * np.abs(probs - 0.5)

    def compute_novelty(self, X):
        """u_nov(x) = min_{c in {0,1}} (x - mu_c)^T Sigma^{-1} (x - mu_c)"""
        X = np.asarray(X, dtype=float)
        X_scaled = self.scaler.transform(X)

        diff_0 = X_scaled - self.mu_0_
        dist_0 = np.sum((diff_0 @ self.inv_cov_) * diff_0, axis=1)

        diff_1 = X_scaled - self.mu_1_
        dist_1 = np.sum((diff_1 @ self.inv_cov_) * diff_1, axis=1)

        return np.minimum(dist_0, dist_1)

    def predict_selection(self, X, probs):
        """
        Returns binary rejection mask r(x) where 1 = Predict, 0 = Abstain.
        """
        u_amb = self.compute_ambiguity(probs)
        u_nov = self.compute_novelty(X)
        r = (u_amb <= self.tau_amb) & (u_nov <= self.tau_nov)
        return r.astype(int)

    def calibrate_thresholds(self, X_val, y_val, probs_val, risk_ceiling=0.15):
        """
        Calibrates (tau_amb, tau_nov) on validation fold to maximize coverage
        subject to selective classification risk <= risk_ceiling.
        """
        X_val = np.asarray(X_val, dtype=float)
        y_val = np.asarray(y_val, dtype=int)
        probs_val = np.asarray(probs_val, dtype=float)

        u_amb = self.compute_ambiguity(probs_val)
        u_nov = self.compute_novelty(X_val)

        # Candidate threshold percentiles
        amb_grid = np.percentile(u_amb, np.linspace(50, 100, 25))
        nov_grid = np.percentile(u_nov, np.linspace(50, 100, 25))

        best_cov = -1.0
        best_tau_amb = 1.0
        best_tau_nov = np.inf

        for t_amb in amb_grid:
            for t_nov in nov_grid:
                selected = (u_amb <= t_amb) & (u_nov <= t_nov)
                cov = np.mean(selected)
                if cov >= 0.40:  # Minimum acceptable coverage
                    preds = (probs_val[selected] >= 0.5).astype(int)
                    sel_risk = np.mean(preds != y_val[selected])
                    if sel_risk <= risk_ceiling and cov > best_cov:
                        best_cov = cov
                        best_tau_amb = t_amb
                        best_tau_nov = t_nov

        self.tau_amb = float(best_tau_amb)
        self.tau_nov = float(best_tau_nov)
        return self.tau_amb, self.tau_nov


class SoftmaxResponseRejector:
    """
    Standard Softmax Response Confidence Thresholding (Geifman & El-Yaniv 2017):
    r(x) = (max(p, 1-p) >= tau)
    """
    def __init__(self, tau=0.5):
        self.tau = tau

    def predict_selection(self, probs):
        probs = np.asarray(probs, dtype=float)
        conf = np.maximum(probs, 1.0 - probs)
        return (conf >= self.tau).astype(int)

    def calibrate_threshold(self, y_val, probs_val, target_coverage):
        probs_val = np.asarray(probs_val, dtype=float)
        conf = np.maximum(probs_val, 1.0 - probs_val)
        self.tau = float(np.percentile(conf, (1.0 - target_coverage) * 100.0))
        return self.tau


def compute_risk_coverage_curve(y_true, probs, uncertainty_scores, coverages=None):
    """
    Computes selective risk across target coverage levels Phi in [0.50, 1.00]
    and the Area Under the Risk-Coverage Curve (AURC).
    """
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=float)
    uncertainty_scores = np.asarray(uncertainty_scores, dtype=float)

    if coverages is None:
        coverages = np.linspace(0.60, 1.00, 21)

    sorted_indices = np.argsort(uncertainty_scores)  # Ascending uncertainty
    N = len(y_true)
    risks = []

    for cov in coverages:
        k = max(int(np.round(cov * N)), 1)
        covered_idx = sorted_indices[:k]
        preds = (probs[covered_idx] >= 0.5).astype(int)
        err = np.mean(preds != y_true[covered_idx])
        risks.append(float(err))

    aurc = float(np.trapezoid(risks, coverages))
    return {
        "coverages": coverages.tolist(),
        "selective_risks": risks,
        "aurc": aurc
    }
