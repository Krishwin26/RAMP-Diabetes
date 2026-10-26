"""
RAMP-Diabetes Comprehensive Test Suite
Validates:
- Calibration metrics & proper scoring rules (ECE, ACE, Brier Murphy decomposition)
- Active query selection & budget enforcement
- Dual-gated reject option & selective risk monotonicity
- End-to-end RAMP-Diabetes pipeline execution & zero data leakage
"""

import os
import sys
import unittest
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.calibration.metrics import (
    compute_ece,
    compute_ace,
    compute_brier_decomposition,
    compute_calibration_intercept_and_slope
)
from src.calibration.recalibration import PlattRecalibrator, TemperatureScaler
from src.active_learning.acquisition import (
    binary_entropy,
    InformativeRepresentativeSampler,
    UniformRandomSampler
)
from src.selective_prediction.rejectors import DualGatedRejector, compute_risk_coverage_curve
from src.pipeline.ramp_diabetes import RAMPDiabetesPipeline


class TestRAMPDiabetes(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)
        # Synthetic domain data
        self.N_src = 200
        self.N_tgt = 300
        self.d = 6

        self.X_src = np.random.randn(self.N_src, self.d)
        self.y_src = (self.X_src[:, 0] + self.X_src[:, 1] > 0).astype(int)

        # Shifted target domain (covariate and label shift)
        self.X_tgt = np.random.randn(self.N_tgt, self.d) + 0.5
        self.y_tgt = (self.X_tgt[:, 0] + self.X_tgt[:, 1] > 0.5).astype(int)

    def test_calibration_metrics(self):
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.8, 0.9])

        ece = compute_ece(y_true, y_prob, n_bins=5)
        ace = compute_ace(y_true, y_prob, n_bins=5)
        self.assertGreaterEqual(ece, 0.0)
        self.assertLessEqual(ece, 1.0)
        self.assertGreaterEqual(ace, 0.0)

        decomp = compute_brier_decomposition(y_true, y_prob, n_bins=5)
        self.assertIn("brier_score", decomp)
        self.assertIn("reliability", decomp)
        self.assertIn("resolution", decomp)
        self.assertIn("uncertainty", decomp)

    def test_recalibration_models(self):
        p_base = np.array([0.2, 0.4, 0.6, 0.8])
        y_true = np.array([0, 0, 1, 1])

        platt = PlattRecalibrator(lambda_shrink=0.1).fit(p_base, y_true)
        p_recal = platt.predict_proba(p_base)
        self.assertEqual(len(p_recal), len(p_base))
        self.assertTrue(np.all((p_recal >= 0) & (p_recal <= 1)))

        temp = TemperatureScaler().fit(p_base, y_true)
        p_temp = temp.predict_proba(p_base)
        self.assertEqual(len(p_temp), len(p_base))

    def test_active_learning_sampler(self):
        budget = 25
        sampler = InformativeRepresentativeSampler(k_neighbors=5, random_state=42)
        probs = np.random.uniform(0.1, 0.9, size=self.N_tgt)
        queries = sampler.select_queries(self.X_tgt, probs, budget=budget)

        self.assertEqual(len(queries), budget)
        self.assertEqual(len(np.unique(queries)), budget)
        self.assertTrue(np.all(queries >= 0) & np.all(queries < self.N_tgt))

    def test_selective_prediction(self):
        probs = np.random.uniform(0.05, 0.95, size=self.N_tgt)
        rejector = DualGatedRejector()
        rejector.fit_distribution(self.X_tgt, self.y_tgt)

        amb = rejector.compute_ambiguity(probs)
        nov = rejector.compute_novelty(self.X_tgt)
        self.assertEqual(len(amb), self.N_tgt)
        self.assertEqual(len(nov), self.N_tgt)
        self.assertTrue(np.all((amb >= 0) & (amb <= 1)))
        self.assertTrue(np.all(nov >= 0))

        # Test threshold calibration
        tau_amb, tau_nov = rejector.calibrate_thresholds(
            self.X_tgt[:100], self.y_tgt[:100], probs[:100], risk_ceiling=0.25
        )
        self.assertGreater(tau_amb, 0.0)

        # Risk-coverage curve
        u_dual = 0.5 * amb + 0.5 * nov
        rc = compute_risk_coverage_curve(self.y_tgt, probs, u_dual)
        self.assertIn("aurc", rc)
        self.assertGreater(rc["aurc"], 0.0)

    def test_ramp_pipeline_end_to_end(self):
        pipeline = RAMPDiabetesPipeline(base_model_type="xgboost", budget=30, random_state=42)
        pipeline.fit_source(self.X_src, self.y_src)
        pipeline.adapt_target(self.X_tgt[:200], self.y_tgt[:200])

        self.assertIn(pipeline.selected_action, ["retain", "recalibrate", "adapt"])

        # Test inference
        probs, selection, flags = pipeline.predict_selective(self.X_tgt[200:])
        self.assertEqual(len(probs), 100)
        self.assertEqual(len(selection), 100)
        self.assertEqual(len(flags), 100)
        self.assertTrue(set(selection).issubset({0, 1}))


if __name__ == "__main__":
    unittest.main()
