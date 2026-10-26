"""
Master Experiment Runner: Executes All 5 Formal Benchmark Experiments
"""

import os
import sys
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from experiments.experiment_1_label_efficiency import run_experiment_1
from experiments.experiment_2_risk_coverage import run_experiment_2
from experiments.experiment_3_calibration import run_experiment_3
from experiments.experiment_4_fairness_subgroups import run_experiment_4
from experiments.experiment_5_ablations import run_experiment_5


def run_all():
    start_time = time.time()
    print("\n" + "#"*80)
    print("RAMP-DIABETES: COMPREHENSIVE EXPERIMENTAL SUITE EXECUTION")
    print("#"*80)

    # Experiment 1
    t0 = time.time()
    df_exp1 = run_experiment_1(n_seeds=3, budgets=[25, 50, 75, 100, 150, 200])
    print(f">> Experiment 1 completed in {time.time() - t0:.1f}s")

    # Experiment 2
    t0 = time.time()
    df_exp2_curves, df_exp2_aurc = run_experiment_2(n_seeds=3)
    print(f">> Experiment 2 completed in {time.time() - t0:.1f}s")

    # Experiment 3
    t0 = time.time()
    df_exp3 = run_experiment_3(seed=42)
    print(f">> Experiment 3 completed in {time.time() - t0:.1f}s")

    # Experiment 4
    t0 = time.time()
    df_exp4 = run_experiment_4(seed=42)
    print(f">> Experiment 4 completed in {time.time() - t0:.1f}s")

    # Experiment 5
    t0 = time.time()
    df_exp5 = run_experiment_5(n_seeds=3, budget=100)
    print(f">> Experiment 5 completed in {time.time() - t0:.1f}s")

    total_time = time.time() - start_time
    print("\n" + "="*80)
    print(f"ALL 5 EXPERIMENTS EXECUTED SUCCESSFULLY IN {total_time:.1f}s ({total_time/60:.2f} mins)!")
    print("="*80)


if __name__ == "__main__":
    run_all()
