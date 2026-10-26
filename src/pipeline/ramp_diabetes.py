"""
RAMP-Diabetes: Complete Bi-Level Reliability-Aware Adaptation and Selective Prediction Architecture
Hierarchical Policy:
- Level 1: Population Maintenance Policy (Active Querying, 5-Fold Out-of-Sample Reliability, Minimal Complexity Action Selection)
- Level 2: Patient-Level Selective Prediction (Dual-Gated Ambiguity + Epistemic Novelty Reject Option)
"""

import numpy as np
from scipy.special import logit, expit
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from ..models.base_models import get_base_model
from ..calibration.recalibration import PlattRecalibrator
from ..calibration.metrics import compute_ece, compute_brier_decomposition
from ..active_learning.acquisition import InformativeRepresentativeSampler
from ..selective_prediction.rejectors import DualGatedRejector


class ResidualTreeStacker:
    """
    Action a2: Residual Target Adaptation (Shallow tree boosting on top of recalibrated log-odds)
    logit(p_adapt) = logit(p_recal) + h_psi(x)
    """
    def __init__(self, recalibrator, n_estimators=20, max_depth=2, learning_rate=0.05, random_state=42):
        self.recalibrator = recalibrator
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.residual_tree_ = None

    def fit(self, X_target, y_target, base_probs_target):
        # 1. Base recalibrated probabilities and log-odds
        p_recal = self.recalibrator.predict_proba(base_probs_target).clip(1e-6, 1.0 - 1e-6)
        margin_recal = logit(p_recal)

        # 2. Fit shallow constrained residual tree ensemble to predict residual error (gradient)
        self.residual_tree_ = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            reg_alpha=1.0,
            reg_lambda=5.0,
            eval_metric="logloss",
            random_state=self.random_state,
            n_jobs=1
        )
        self.residual_tree_.fit(X_target, y_target, base_margin=margin_recal)
        return self

    def predict_proba(self, X, base_probs):
        p_recal = self.recalibrator.predict_proba(base_probs).clip(1e-6, 1.0 - 1e-6)
        margin_recal = logit(p_recal)
        p_adapt = self.residual_tree_.predict_proba(X, base_margin=margin_recal)[:, 1]
        return p_adapt


class RAMPDiabetesPipeline:
    """
    Master RAMP-Diabetes System.
    """
    def __init__(
        self,
        base_model_type="xgboost",
        budget=100,
        risk_ceiling=0.15,
        gamma_ece=0.5,
        gamma_complexity=0.005,
        random_state=42
    ):
        self.base_model_type = base_model_type
        self.budget = budget
        self.risk_ceiling = risk_ceiling
        self.gamma_ece = gamma_ece
        self.gamma_complexity = gamma_complexity
        self.random_state = random_state

        # Models & Modules
        self.f_base = None
        self.f_star = None
        self.selected_action = None  # "retain" (a0), "recalibrate" (a1), "adapt" (a2)
        self.action_scores = {}
        self.sampler = InformativeRepresentativeSampler(random_state=random_state)
        self.rejector = DualGatedRejector()
        self.recalibrator = None
        self.adapter = None

    def fit_source(self, X_source, y_source):
        """Step 1: Train base model on source domain D_S (e.g. NHANES)."""
        print(f"[RAMP-Diabetes] Training source base model ({self.base_model_type}) on N={len(X_source):,}...")
        self.f_base = get_base_model(self.base_model_type, random_state=self.random_state)
        self.f_base.fit(X_source, y_source)
        return self

    def adapt_target(self, X_pool_target, y_pool_target=None):
        """
        Level 1: Population Policy
        1. Select budget B using Informative-Representative active query selection.
        2. Evaluate a0 (retain), a1 (recalibrate), a2 (adapt) via 5-fold CV on acquired L_T.
        3. Choose minimal-complexity regularized reliability action.
        """
        # Step 1.1: Query target budget B
        base_probs_pool = self.f_base.predict_proba(X_pool_target)[:, 1]
        print(f"[RAMP-Diabetes] Actively selecting B={self.budget} informative-representative target queries...")
        selected_indices = self.sampler.select_queries(X_pool_target, base_probs_pool, self.budget)

        X_L_T = X_pool_target[selected_indices]
        if y_pool_target is None:
            raise ValueError("Target ground truth labels must be provided for simulated active query oracle.")
        y_L_T = y_pool_target[selected_indices]

        print(f"[RAMP-Diabetes] Acquired L_T: {len(X_L_T)} samples with {np.sum(y_L_T)} positive events.")

        # Step 1.2: Evaluate Candidate Updating Actions via 5-Fold Stratified CV on L_T
        skf = StratifiedKFold(n_splits=min(5, max(2, int(np.sum(y_L_T)))), shuffle=True, random_state=self.random_state)

        # Storage for out-of-fold predictions
        oof_preds_a0 = np.zeros(len(y_L_T))
        oof_preds_a1 = np.zeros(len(y_L_T))
        oof_preds_a2 = np.zeros(len(y_L_T))

        for train_idx, val_idx in skf.split(X_L_T, y_L_T):
            X_tr, y_tr = X_L_T[train_idx], y_L_T[train_idx]
            X_va, y_va = X_L_T[val_idx], y_L_T[val_idx]

            p_base_tr = self.f_base.predict_proba(X_tr)[:, 1]
            p_base_va = self.f_base.predict_proba(X_va)[:, 1]

            # a0: Retain source
            oof_preds_a0[val_idx] = p_base_va

            # a1: Platt Recalibration with slope shrinkage
            recal = PlattRecalibrator(lambda_shrink=0.1).fit(p_base_tr, y_tr)
            oof_preds_a1[val_idx] = recal.predict_proba(p_base_va)

            # a2: Residual Tree Stacking
            adapt = ResidualTreeStacker(recal, random_state=self.random_state).fit(X_tr, y_tr, p_base_tr)
            oof_preds_a2[val_idx] = adapt.predict_proba(X_va, p_base_va)

        # Compute Regularized Out-of-Sample Reliability Score:
        # Score = Brier + gamma_1 * ECE + gamma_2 * Complexity
        actions = [
            ("retain", oof_preds_a0, 0),
            ("recalibrate", oof_preds_a1, 2),
            ("adapt", oof_preds_a2, 10)
        ]

        best_score = float("inf")
        best_action = None

        print("\n--- Model Maintenance Action Selection Evaluation on L_T ---")
        for name, preds, complexity in actions:
            brier = compute_brier_decomposition(y_L_T, preds)["brier_score"]
            ece = compute_ece(y_L_T, preds)
            reg_score = brier + self.gamma_ece * ece + self.gamma_complexity * complexity
            self.action_scores[name] = {
                "brier": brier,
                "ece": ece,
                "complexity": complexity,
                "reg_score": reg_score
            }
            print(f"Action '{name}': Brier={brier:.4f}, ECE={ece:.4f}, Complexity={complexity} -> RegScore={reg_score:.4f}")
            if reg_score < best_score:
                best_score = reg_score
                best_action = name

        self.selected_action = best_action
        print(f"[RAMP-Diabetes] Deployed Policy Selected: Action '{self.selected_action}'\n")

        # Fit final selected action on the complete L_T set
        p_base_all = self.f_base.predict_proba(X_L_T)[:, 1]
        self.recalibrator = PlattRecalibrator(lambda_shrink=0.1).fit(p_base_all, y_L_T)
        self.adapter = ResidualTreeStacker(self.recalibrator, random_state=self.random_state).fit(X_L_T, y_L_T, p_base_all)

        # Step 2: Fit Reject Option and Calibrate Dual Thresholds
        self.rejector.fit_distribution(X_target=np.vstack([X_L_T, X_pool_target[:min(5000, len(X_pool_target))]]), y_target=None)
        
        # Predict on L_T to calibrate thresholds
        selected_probs_LT = self.predict_probabilities(X_L_T)
        self.rejector.calibrate_thresholds(
            X_val=X_L_T,
            y_val=y_L_T,
            probs_val=selected_probs_LT,
            risk_ceiling=self.risk_ceiling
        )
        print(f"[RAMP-Diabetes] Calibrated Dual Reject Thresholds: tau_amb={self.rejector.tau_amb:.4f}, tau_nov={self.rejector.tau_nov:.4f}")
        return self

    def predict_probabilities(self, X):
        """Outputs calibrated predicted probabilities according to selected action."""
        p_base = self.f_base.predict_proba(X)[:, 1]
        if self.selected_action == "retain":
            return p_base
        elif self.selected_action == "recalibrate":
            return self.recalibrator.predict_proba(p_base)
        elif self.selected_action == "adapt":
            return self.adapter.predict_proba(X, p_base)
        else:
            return p_base

    def predict_selective(self, X):
        """
        Level 2: Instance-Level Policy
        Returns:
        - probs: calibrated predicted risk
        - selection: binary mask r(x) in {0, 1}
        - flags: string diagnoses ('RELIABLE', 'BOUNDARY_AMBIGUITY', 'OUT_OF_DISTRIBUTION_NOVELTY')
        """
        probs = self.predict_probabilities(X)
        selection = self.rejector.predict_selection(X, probs)

        u_amb = self.rejector.compute_ambiguity(probs)
        u_nov = self.rejector.compute_novelty(X)

        flags = []
        for i in range(len(X)):
            if selection[i] == 1:
                flags.append("RELIABLE")
            else:
                if u_amb[i] > self.rejector.tau_amb:
                    flags.append("BOUNDARY_AMBIGUITY")
                else:
                    flags.append("OUT_OF_DISTRIBUTION_NOVELTY")

        return probs, selection, np.array(flags)
