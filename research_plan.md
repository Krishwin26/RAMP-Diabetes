# RAMP-Diabetes: Phased Research Execution Plan

**Project Title:** Reliability-Aware Adaptation of Diabetes Risk Prediction Models Under Population Shift and Limited Target Labels  
**Research Environments:** Cross-Platform Compatible (Dedicated Workstations [Linux/Windows with CUDA/CPU] & Apple Silicon MacBooks [macOS with MPS/CPU])  
**Target Execution Timeline:** 12-Week Structured Research Schedule  
**Author:** Senior Machine Learning & Biomedical AI Research Agent  
**Date:** October 2026  
**Document Status:** Actionable Implementation Plan (Deliverable 8)

---

## 1. Cross-Platform Compute Profiling & Environmental Agnosticism

The research project is designed to be **environment-agnostic and highly portable**, executing seamlessly across dedicated research workstations (Linux/Windows) and portable Apple Silicon MacBooks (M1/M2/M3/M4 series running macOS) for the following concrete technical reasons:

1. **Tabular Machine Learning Efficiency:** Unlike generative LLMs or 3D volumetric medical imaging, clinical tabular risk prediction benchmarks operate on structured matrices ($N \approx 15,000$ for NHANES; $N \approx 400,000$ per annual BRFSS cycle, $d \approx 10-15$ features). The working memory footprint remains below $1.5$ GB across all training phases.
2. **Device-Agnostic Tree Boosting:** Both XGBoost and LightGBM utilize optimized histogram-based algorithms (`tree_method='hist'`) that execute at near-instantaneous speeds:
   * On **Workstations (Linux/Windows)**: Accelerated via multi-threaded OpenMP CPU cores or NVIDIA CUDA (`device='cuda'`).
   * On **MacBooks (macOS)**: Accelerated via native Apple Silicon multi-core execution (Accelerate/OpenMP framework) and CPU SIMD instructions. A 100-tree ensemble on 100,000 rows trains in $< 1$ second on either architecture.
3. **Dynamic PyTorch Hardware Fallback:** Neural baselines (DANN, MLP, SelectiveNet) and embedding operations use standard device auto-detection:
   ```python
   device = torch.device(
       "cuda" if torch.cuda.is_available() else 
       ("mps" if torch.backends.mps.is_available() else "cpu")
   )
   ```
   Apple Silicon's unified memory architecture and Metal Performance Shaders (MPS) execute these compact tabular neural architectures efficiently without memory transfer bottlenecks.
4. **Reproducible Environment Management:** All dependencies (`scikit-learn`, `xgboost`, `lightgbm`, `optuna`, `torch`) are defined through standard `pyproject.toml` and `environment.yml` specifications, ensuring identical seed reproducibility and numerical parity across platforms.
5. **Simulation Runtime:** Simulating 50 rounds of active acquisition across 10 random seeds completes in $< 2$ hours total runtime on any modern workstation or MacBook.

---

## 2. Phased Research Roadmap (12 Weeks)

### Phase 1: Data Acquisition, Quality Control, and Harmonization (Weeks 1–2)
* **Task 1.1: NHANES Download & Preprocessing (Source Cohort):**
  * Download CDC NHANES cycles: 2013-2014, 2015-2016, 2017-2018, and 2017-March 2020 pre-pandemic cycle from official CDC FTP / XPT files.
  * Extract standardized non-invasive predictors: Age (`RIDAGEYR`), Sex (`RIAGENDR`), Race/Ethnicity (`RIDRETH3`), BMI (`BMXBMI`), Waist Circumference (`BMXWAIST`), Systolic BP (`BPXSY1`), Diastolic BP (`BPXDI1`), Smoking Status (`SMQ020`), Physical Activity (`PAQ605`), Family History of Diabetes (`MCQ300c`), Self-reported General Health (`HSD010`).
  * Define ground-truth diabetes label: Diagnosed diabetes (`DIQ010 == 1`) OR Fasting Plasma Glucose $\ge 126$ mg/dL (`LBXGLU`) OR Glycohemoglobin HbA1c $\ge 6.5\%$ (`LBXGH`).
* **Task 1.2: BRFSS Download & Preprocessing (Target Cohort):**
  * Download CDC BRFSS annual surveillance data: 2020, 2021, and 2022 ASCII / SAS transport files.
  * Align overlapping non-invasive predictors with NHANES: Age (`_AGEG5YR`), Sex (`_SEX`), BMI (`_BMI5`), High Blood Pressure (`_RFHYPE6`), Smoking (`_SMOKER3`), Exercise (`_TOTINDA`), General Health (`GENHLTH`).
  * Define target diabetes label: Self-reported doctor diagnosis (`DIABETE4 == 1`).
* **Task 1.3: Feature Harmonization & Incompatibility Audit:**
  * Construct a semantic mapping dictionary between NHANES continuous measurements and BRFSS categorical/binned indicators.
  * Verify missingness patterns; implement MissForest or Iterative Imputer on training sets with strict isolation of validation and test folds (zero data leakage).
  * Document dataset discrepancies in a data-audit report.

### Phase 2: Base Model Development & Shift Diagnostic (Weeks 3–4)
* **Task 2.1: Implement Source Models:**
  * Train baseline classifiers on NHANES:
    1. L2-Regularized Logistic Regression (standard clinical benchmark).
    2. Random Forest (`scikit-learn`).
    3. XGBoost / LightGBM with hyperparameter tuning via Optuna (5-fold cross-validation on NHANES development split).
    4. Multi-Layer Perceptron (MLP) with Dropout and Batch Normalization.
* **Task 2.2: Evaluate Internal vs. External Generalization:**
  * Internal validation: 5-fold cross-validation and held-out 20% test split within NHANES.
  * External validation: Direct deployment onto BRFSS without adaptation.
  * Quantify degradation across AUROC, AUPRC, Brier score, ECE, calibration slope, and demographic parity difference.
* **Task 2.3: Distribution Shift Diagnostics:**
  * Calculate Maximum Mean Discrepancy (MMD) with RBF kernel and Wasserstein distance between NHANES and BRFSS covariate representations.
  * Perform subpopulation auditing: evaluate AUROC degradation across age brackets ($<40, 40-59, \ge 60$) and BMI categories.

### Phase 3: Baseline Implementations & Adaptation Suite (Weeks 5–6)
* **Task 3.1: Model Recalibration Baselines:**
  * Implement Temperature Scaling (Guo et al., 2017).
  * Implement Platt Scaling / Logistic Recalibration (intercept and slope adjustment; Steyerberg et al., 2004).
  * Implement Beta / Dirichlet Calibration (Kull et al., 2019).
* **Task 3.2: Domain Adaptation Baselines:**
  * Domain-Adversarial Neural Networks (DANN; Ganin et al., 2016).
  * Deep CORAL covariance alignment (Sun & Saenko, 2016).
  * Test-time entropy minimization (Tent; Wang et al., 2021).
* **Task 3.3: Active Learning Baselines:**
  * Uniform random target sampling (Passive baseline).
  * Margin sampling & Entropy sampling (Settles, 2009).
  * Core-set geometric sampling (Sener & Savarese, 2018).
  * BADGE gradient-space diversity sampling (Ash et al., 2020).
  * CLUE clustering uncertainty-weighted embeddings (Prabhu et al., 2021).
* **Task 3.4: Selective Prediction Baselines:**
  * Softmax response thresholding (Geifman & El-Yaniv, 2017).
  * SelectiveNet with integrated reject head (Geifman & El-Yaniv, 2019).
  * Consistent learning-to-defer loss (Mozannar & Sontag, 2020).

### Phase 4: RAMP-Diabetes Implementation & Tuning (Weeks 7–8)
* **Task 4.1: Module 1 — Target Active Query Policy:**
  * Implement joint predictive entropy $\times$ KDE feature density selection on the unlabelled target pool $\mathcal{U}_T$.
  * Benchmark query times and sample efficiency across budgets $B \in \{25, 50, 75, 100, 150, 200\}$.
* **Task 4.2: Module 2 — Hierarchical Action Selection Engine:**
  * Implement out-of-fold cross-validation evaluation on acquired $\mathcal{L}_T$.
  * Compare regularized Brier score + ECE across Action $a_0$ (Retain), Action $a_1$ (Recalibrate), and Action $a_2$ (Residual Tree Adaptation).
  * Implement automated action selection rule.
* **Task 4.3: Module 3 — Dual-Threshold Reject Option:**
  * Implement Ambiguity score ($|p - 0.5|$) and Novelty score (shrinkage Mahalanobis distance).
  * Implement threshold calibration algorithm to guarantee user-defined selective risk bound $\epsilon_{\text{target}}$.
* **Task 4.4: Module Integration:**
  * Package into a modular, clean Python package with PyTorch and Scikit-Learn interfaces (`ramp_diabetes`).

### Phase 5: Comprehensive Empirical Evaluation (Weeks 9–10)
* **Experiment 1: Target Label Budget Efficiency Curves:**
  * Plot AUROC, Brier score, and ECE as a function of target label budget $B \in [0, 200]$ comparing RAMP-Diabetes against Random Sampling, CLUE, DANN, and Static Retraining.
* **Experiment 2: Selective Prediction & Risk-Coverage Analysis:**
  * Plot Risk-Coverage curves comparing RAMP-Diabetes against SelectiveNet and Softmax Response across coverage rates from 60% to 100%.
* **Experiment 3: Calibration & Reliability Assessment:**
  * Produce reliability diagrams (calibration curves) before and after adaptation; report ECE, Adaptive Calibration Error (ACE), and Brier score.
* **Experiment 4: Subpopulation & Fairness Auditing:**
  * Measure worst-group AUROC and calibration slope across age ($\ge 60$ vs. $< 60$) and race/ethnicity subgroups.
* **Experiment 5: Comprehensive Ablation Study:**
  * Remove active query module (replace with random sampling).
  * Remove hierarchical action selection (force adaptation $a_2$).
  * Remove novelty rejector (use ambiguity only).
  * Remove ambiguity rejector (use novelty only).
* **Statistical Rigor:**
  * Execute all experiments across 10 distinct random seeds.
  * Report 95% bootstrap confidence intervals ($1,000$ bootstrap iterations) and Wilcoxon signed-rank test $p$-values.

### Phase 6: Manuscript Preparation & LaTeX Finalization (Weeks 11–12)
* **Task 6.1:** Draft complete empirical results section and generate publication-quality vector plots (Matplotlib/Seaborn).
* **Task 6.2:** Conduct rigorous internal peer-review audit against the TRIPOD+AI checklist (Collins et al., 2024).
* **Task 6.3:** Finalize Overleaf LaTeX project, ensuring zero compilation errors and verified BibTeX entries.
* **Task 6.4:** Open-source code repository with full documentation, environment YAML, and reproducibility scripts.

---

## 3. Experimental Controls and Methodological Safeguards

To prevent methodological flaws common in clinical machine learning, the project enforces the following mandatory safeguards:

1. **Patient-Level Separation:** All splits are strictly separated at the unique participant identifier level (`SEQN` in NHANES; `_PSU` / `_STSTR` survey design variables in BRFSS). Repeated observations across survey cycles never cross training and evaluation folds.
2. **Strict Test Isolation:** The target evaluation test set is locked and never accessed during active query selection, model recalibration, or threshold tuning. All policy decisions are made using $\mathcal{L}_T$ cross-validation or unlabelled $\mathcal{U}_T$.
3. **Survey Weight Handling:** Evaluation scripts report both unweighted performance (standard ML metric) and survey-weighted metrics (using CDC sampling weights `WTMEC2YR` and `_LLCPWT`) to assess true population-level clinical impact.
4. **Reproducibility Guarantee:** All preprocessing pipelines, random seed configurations, and hyperparameters are pinned in config files (`configs/default.yaml`).
