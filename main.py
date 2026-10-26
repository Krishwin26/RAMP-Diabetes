"""
RAMP-Diabetes: Main Entry Point
CLI to run data acquisition, harmonization, training, selective prediction, and all experiments.
"""

import os
import sys
import argparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


def main():
    parser = argparse.ArgumentParser(description="RAMP-Diabetes End-to-End System")
    parser.add_argument("--step", choices=["download", "harmonize", "train", "experiments", "all"], default="all",
                        help="Execution step: download data, harmonize, train model, run experiments, or all")
    parser.add_argument("--seeds", type=int, default=3, help="Number of random seeds for experimental replication")

    args = parser.parse_args()

    if args.step in ["download", "all"]:
        from data.download_datasets import download_nhanes, download_brfss
        download_nhanes()
        download_brfss()

    if args.step in ["harmonize", "all"]:
        from data.harmonize_datasets import process_nhanes, process_brfss, generate_harmonization_audit
        nhanes = process_nhanes()
        brfss = process_brfss()
        generate_harmonization_audit(nhanes, brfss)

    if args.step in ["experiments", "all"]:
        from experiments.run_all_experiments import run_all
        run_all()

    print("\n[RAMP-DIABETES EXECUTION FINISHED SUCCESSFULLY]")


if __name__ == "__main__":
    main()
