"""
RAMP-Diabetes Probability Recalibration Suite
Implements:
- Regularized Platt / Logistic Recalibration with slope shrinkage (Steyerberg et al. 2004)
- Temperature Scaling (Guo et al. 2017)
- Beta Calibration (Kull et al. 2019)
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logit, expit
from sklearn.base import BaseEstimator, ClassifierMixin


class PlattRecalibrator(BaseEstimator, ClassifierMixin):
    """
    Two-parameter Logistic Recalibrator with L2 Shrinkage on Slope:
    logit(p*) = alpha + beta * logit(p_base)
    Objective:
    min_{alpha, beta} BCE(p*, y) + lambda_shrink * (beta - 1)^2
    """
    def __init__(self, lambda_shrink=0.1):
        self.lambda_shrink = lambda_shrink
        self.alpha_ = 0.0
        self.beta_ = 1.0

    def fit(self, p_base, y_true):
        p_base = np.asarray(p_base, dtype=float).clip(1e-7, 1 - 1e-7)
        y_true = np.asarray(y_true, dtype=float)
        z = logit(p_base)

        def loss_fn(params):
            a, b = params
            p_adj = expit(a + b * z).clip(1e-7, 1 - 1e-7)
            bce = -np.mean(y_true * np.log(p_adj) + (1.0 - y_true) * np.log(1.0 - p_adj))
            penalty = self.lambda_shrink * ((b - 1.0) ** 2)
            return bce + penalty

        # Initial guess: a=0 (no intercept shift), b=1 (no slope shift)
        res = minimize(loss_fn, x0=[0.0, 1.0], method="L-BFGS-B", bounds=[(-10.0, 10.0), (0.01, 10.0)])
        if res.success:
            self.alpha_, self.beta_ = float(res.x[0]), float(res.x[1])
        else:
            self.alpha_, self.beta_ = 0.0, 1.0
        return self

    def predict_proba(self, p_base):
        p_base = np.asarray(p_base, dtype=float).clip(1e-7, 1 - 1e-7)
        z = logit(p_base)
        p_recal = expit(self.alpha_ + self.beta_ * z)
        return p_recal


class TemperatureScaler(BaseEstimator, ClassifierMixin):
    """
    Single-parameter Temperature Scaling:
    logit(p*) = logit(p_base) / T
    """
    def __init__(self):
        self.temperature_ = 1.0

    def fit(self, p_base, y_true):
        p_base = np.asarray(p_base, dtype=float).clip(1e-7, 1 - 1e-7)
        y_true = np.asarray(y_true, dtype=float)
        z = logit(p_base)

        def loss_fn(t):
            temp = float(t[0])
            p_adj = expit(z / max(temp, 1e-4)).clip(1e-7, 1 - 1e-7)
            return -np.mean(y_true * np.log(p_adj) + (1.0 - y_true) * np.log(1.0 - p_adj))

        res = minimize(loss_fn, x0=[1.0], method="L-BFGS-B", bounds=[(0.01, 10.0)])
        if res.success:
            self.temperature_ = float(res.x[0])
        else:
            self.temperature_ = 1.0
        return self

    def predict_proba(self, p_base):
        p_base = np.asarray(p_base, dtype=float).clip(1e-7, 1 - 1e-7)
        z = logit(p_base)
        return expit(z / self.temperature_)


class BetaRecalibrator(BaseEstimator, ClassifierMixin):
    """
    Beta Calibration (Kull et al. 2019):
    logit(p*) = a * ln(p) - b * ln(1 - p) + c
    """
    def __init__(self, l2_reg=0.01):
        self.l2_reg = l2_reg
        self.a_ = 1.0
        self.b_ = 1.0
        self.c_ = 0.0

    def fit(self, p_base, y_true):
        p_base = np.asarray(p_base, dtype=float).clip(1e-7, 1 - 1e-7)
        y_true = np.asarray(y_true, dtype=float)
        ln_p = np.log(p_base)
        ln_1_minus_p = np.log(1.0 - p_base)

        def loss_fn(params):
            a, b, c = params
            z = a * ln_p - b * ln_1_minus_p + c
            p_adj = expit(z).clip(1e-7, 1 - 1e-7)
            bce = -np.mean(y_true * np.log(p_adj) + (1.0 - y_true) * np.log(1.0 - p_adj))
            penalty = self.l2_reg * ((a - 1.0) ** 2 + (b - 1.0) ** 2 + c ** 2)
            return bce + penalty

        res = minimize(loss_fn, x0=[1.0, 1.0, 0.0], method="L-BFGS-B", bounds=[(0.01, 10.0), (0.01, 10.0), (-10.0, 10.0)])
        if res.success:
            self.a_, self.b_, self.c_ = float(res.x[0]), float(res.x[1]), float(res.x[2])
        return self

    def predict_proba(self, p_base):
        p_base = np.asarray(p_base, dtype=float).clip(1e-7, 1 - 1e-7)
        z = self.a_ * np.log(p_base) - self.b_ * np.log(1.0 - p_base) + self.c_
        return expit(z)
