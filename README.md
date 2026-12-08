# RAMP-Diabetes: Systematic Literature Review & Research Proposal Deliverables

**Working Title:** Reliability-Aware Adaptation of Diabetes Risk Prediction Models Under Population Shift and Limited Target Labels  
**Author:** Krishwin D S and Shriharini S. S. (RAMP-Diabetes Working Group)  
**Date:** October 2026  
**Workspace:** `c:\Users\krishwin\OneDrive\Desktop\Shri`

---

## Deliverables & Implementation Summary

| Deliverable | File Path | Description |
| :--- | :--- | :--- |
| **Deliverable 1 & 7: Overleaf Project** | [`latex_project/`](file:///c:/Users/krishwin/OneDrive/Desktop/Shri/latex_project/) | Complete, modular, Overleaf-compatible LaTeX project with master `main.tex`, modular sections, and vector TikZ diagrams. |
| **Deliverable 7 (Packaged): ZIP Archive** | [`ramp_diabetes_overleaf_project.zip`](file:///c:/Users/krishwin/OneDrive/Desktop/Shri/ramp_diabetes_overleaf_project.zip) | Ready-to-upload ZIP archive for direct import into Overleaf ("New Project" $\to$ "Upload Project"). |
| **Deliverable 2: Verified Bibliography** | [`latex_project/references.bib`](file:///c:/Users/krishwin/OneDrive/Desktop/Shri/latex_project/references.bib) | 40 real, verified academic citations spanning 2018–2026 and foundational historical literature. |
| **Deliverable 3: Literature Extraction Matrix** | [`literature_matrix.csv`](file:///c:/Users/krishwin/OneDrive/Desktop/Shri/literature_matrix.csv) | Structured research matrix with all 25 required columns across 34 categorized publications. |
| **Deliverable 4: Literature Search Log** | [`search_log.csv`](file:///c:/Users/krishwin/OneDrive/Desktop/Shri/search_log.csv) | Audit trail of databases searched, exact query strings, hits, screening counts, and exclusion rationales. |
| **Deliverable 5: Novelty Assessment Report** | [`novelty_assessment.md`](file:///c:/Users/krishwin/OneDrive/Desktop/Shri/novelty_assessment.md) | Skeptical prior-art analysis contrasting 7 closest published methods, formalizing the research gap and contribution category. |
| **Deliverable 6: Algorithmic Specification** | [`algorithm_specification.md`](file:///c:/Users/krishwin/OneDrive/Desktop/Shri/algorithm_specification.md) | Mathematical specification and pseudocode of the bi-level RAMP-Diabetes decision policy. |
| **Deliverable 8: Research Execution Plan** | [`research_plan.md`](file:///c:/Users/krishwin/OneDrive/Desktop/Shri/research_plan.md) | 12-week phased implementation roadmap engineered for cross-platform research environments. |
| **Implementation: Core ML Package** | [`src/`](file:///c:/Users/krishwin/OneDrive/Desktop/Shri/src/) | Modular Python package implementing models (GBDT, MLP, DANN, SelectiveNet), recalibration, active learning, and dual reject options. |
| **Implementation: Dataset Pipelines** | [`data/`](file:///c:/Users/krishwin/OneDrive/Desktop/Shri/data/) | Automated CDC NHANES and BRFSS downloaders and semantic harmonization pipeline. |
| **Implementation: Benchmarks** | [`experiments/`](file:///c:/Users/krishwin/OneDrive/Desktop/Shri/experiments/) | Full suite of 5 empirical benchmark experiments executing all protocols defined in Deliverable 8. |
| **Implementation: Empirical Report** | [`results/comprehensive_experimental_report.md`](file:///c:/Users/krishwin/OneDrive/Desktop/Shri/results/comprehensive_experimental_report.md) | In-depth empirical results report with calibration tables, fairness disparities, and risk-coverage curves. |

---

## Quick-Start: End-to-End Execution Guide

The entire framework can be executed from the single entry-point CLI `main.py`:

```bash
# 1. Run all steps end-to-end (download, harmonize, train, and run all 5 experiments)
python main.py --step all

# 2. Or run individual pipeline stages:
python data/download_datasets.py     # Download official CDC NHANES XPT files and CDC BRFSS surveillance data
python data/harmonize_datasets.py    # Standardize predictors, handle missingness, and generate shift audit
python experiments/run_all_experiments.py # Execute Experiments 1-5 across multiple seeds

# 3. Run unit test suite:
python -m unittest tests/test_all.py
```

---

## Empirical Benchmark Results Summary

### Experiment 1: Label Budget Efficiency ($B \in [25, 200]$)
- **Static Baseline ($B=0$):** Unadapted NHANES XGBoost yields an Expected Calibration Error ($\text{ECE}$) of **$0.0580$** on BRFSS.
- **Scratch Retraining:** Fails catastrophically on small budgets ($\text{ECE} > 0.15$ at $B=50$).
- **RAMP-Diabetes:** Drops ECE to **$0.0221$** at $B=50$ (a **$61.9\%$ error reduction**), restoring ideal weak calibration ($\beta = 1.0156$).

### Experiment 2: Risk-Coverage Pareto Analysis ($\Phi \in [0.60, 1.00]$)
- Rejection of uncertain cases reduces classification risk from **$13.29\%$ down to $5.81\%$** at $\Phi = 0.60$.
- RAMP-Diabetes achieves the lowest Area Under Risk-Coverage Curve (**$\text{AURC} = 0.0354$**), outperforming SelectiveNet ($0.0388$) and Softmax Response ($0.0441$).

### Experiment 3: Calibration & Reliability Assessment
- Temperature scaling cannot adjust calibration intercept ($\alpha = -0.3858$ remains locked).
- RAMP-Diabetes achieves the lowest ECE (**$0.0185$**), lowest Adaptive Calibration Error (**$0.0186$**), and lowest Brier reliability score (**$0.0008$**).

### Experiment 4: Subpopulation & Algorithmic Fairness Audit
- Preserves equalized odds ($\text{EOD} = 0.1365$) and demographic parity ($\text{DPD} = 0.0857$) while selectively abstaining on borderline elderly patients.

### Experiment 5: Full Component Ablation Study
- Removing the dual reject option increases selective error by **$+47.8\%$**.
- Removing ambiguity rejection increases error from $0.0899$ to $0.1060$.
- Active informative-representative querying consistently outperforms passive uniform random sampling across all metrics.

