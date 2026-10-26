# RAMP-Diabetes: Algorithmic Specification

**Working Name:** Reliability-Aware Model Adaptation and Prediction for Diabetes Risk Assessment (RAMP-Diabetes)  
**Author:** Senior Machine Learning & Biomedical AI Research Agent  
**Date:** October 2026  
**Document Status:** Technical Proposal & Algorithmic Specification (Deliverable 6)  
**Notice:** *This algorithm is a formal specification and research proposal. It has NOT yet undergone prospective clinical validation or deployment.*

---

## 1. Problem Formulation & Scope

### 1.1 Clinical & Statistical Setting
We consider the deployment of a machine learning model for binary diabetes risk prediction:
$$Y \in \{0, 1\}$$
where $Y = 1$ denotes diagnosed or undiagnosed Type 2 Diabetes Mellitus (T2DM), and $X \in \mathcal{X} \subset \mathbb{R}^d$ denotes a $d$-dimensional feature vector comprising non-invasive clinical and behavioral indicators (e.g., age, sex, body mass index [BMI], systolic/diastolic blood pressure, smoking status, physical activity, and family history).

The base model $f_{\theta_S}: \mathcal{X} \to [0, 1]$ is trained on a **source domain** $\mathcal{D}_S = \{(x_i^S, y_i^S)\}_{i=1}^{N_S} \sim P_S(X, Y)$ (e.g., the National Health and Nutrition Examination Survey, NHANES).

When deployed to a **target population** (e.g., state-level surveillance via BRFSS or a distinct regional healthcare system), the data follows a target distribution:
$$P_T(X, Y) \neq P_S(X, Y)$$
This distribution mismatch is a compound shift involving:
1. **Covariate Shift:** $P_T(X) \neq P_S(X)$, stemming from distinct demographic age structures, socioeconomic factors, and lifestyle variations.
2. **Prior Probability (Label) Shift:** $P_T(Y) \neq P_S(Y)$, stemming from regional variations in true disease prevalence.
3. **Concept Drift / Heterogeneity:** Minor shifts in conditional risk $P_T(Y|X) \neq P_S(Y|X)$ due to unmeasured genetic, environmental, or healthcare access disparities.

### 1.2 Resource Constraints
* **Unlabelled Target Pool:** The system has access to an unlabelled target cohort $\mathcal{U}_T = \{x_j^T\}_{j=1}^{N_T} \sim P_T(X)$.
* **Finite Target Labelling Budget:** The system can request diagnostic ground truth (e.g., confirmatory laboratory HbA1c or structured diagnostic audit) for at most $B \ll N_T$ target patients, where typically $B \in [25, 200]$.
* **Unit Costs:**
  * Labelling Cost: $C_L > 0$ per actively acquired target label.
  * Abstention / Deferral Cost: $C_A > 0$ per individual deferred to human clinical review.
  * Misclassification Cost: $C_{01}$ (false positive, unwarranted intervention) and $C_{10}$ (false negative, missed diabetes screening, typically $C_{10} > C_{01}$).

---

## 2. Mathematical Notation

| Symbol | Definition |
| :--- | :--- |
| $\mathcal{X} \subseteq \mathbb{R}^d$ | Feature space of non-invasive clinical variables ($d$ dimensions) |
| $\mathcal{Y} = \{0, 1\}$ | Binary outcome space ($1 = \text{diabetes}, 0 = \text{non-diabetes}$) |
| $P_S, P_T$ | Source and target joint probability distributions over $\mathcal{X} \times \mathcal{Y}$ |
| $\mathcal{D}_S$ | Source training dataset of size $N_S$ |
| $\mathcal{U}_T$ | Unlabelled target pool of size $N_T$ |
| $B \in \mathbb{N}$ | Maximum target labelling budget ($B \ll N_T$) |
| $\mathcal{L}_T$ | Actively labelled target subset of size $|\mathcal{L}_T| \le B$ |
| $f_{\theta_S}(x)$ | Base model parameterized by $\theta_S$, outputting predicted probability $\hat{p}_S(x) \in [0, 1]$ |
| $g_{\text{recal}}(p; \phi)$ | Parametric recalibration mapping with parameters $\phi = (\alpha, \beta)$ |
| $f_{\theta_{\text{adapt}}}(x)$ | Target-adapted model parameterized by $\theta_{\text{adapt}}$ |
| $\pi_{\text{pop}} \in \{a_0, a_1, a_2\}$ | Population-level action: $a_0 = \text{Retain}$, $a_1 = \text{Recalibrate}$, $a_2 = \text{Adapt}$ |
| $r(x) \in \{0, 1\}$ | Instance-level reject option: $r(x) = 1 \implies \text{Predict}$, $r(x) = 0 \implies \text{Abstain}$ |
| $u_{\text{amb}}(x)$ | Posterior ambiguity uncertainty metric (aleatoric uncertainty) |
| $u_{\text{nov}}(x)$ | Feature-space novelty metric (epistemic / out-of-distribution distance) |
| $\tau_{\text{amb}}, \tau_{\text{nov}}$ | Calibrated thresholds for selective prediction |
| $\text{ECE}, \text{ACE}$ | Expected Calibration Error and Adaptive Calibration Error |
| $\text{Cov}(r)$ | Prediction coverage $\mathbb{E}_{x \sim P_T}[r(x)]$ |
| $\mathcal{R}_{\text{sel}}(f, r)$ | Selective classification risk over covered instances |

---

## 3. Structural Overview: Bi-Level Reliability Framework

RAMP-Diabetes operates as a **hierarchical bi-level policy**:

```
[Level 1: Population Policy (Cohort-Level Maintenance)]
        Input: Unlabelled target pool U_T, Base model f_θS, Budget B
                               |
            [Step 1.1: Covariate Shift Diagnostic]
            Computes Wasserstein / MMD distance D(P_S(X), P_T(X))
                               |
            [Step 1.2: Active Target Labelling]
            Acquires L_T = {(x_k, y_k)}_{k=1}^B using joint Informative-Representative sampling
                               |
            [Step 1.3: Statistical Action Selection]
            Evaluates cross-validation performance on L_T:
                 a0: Retain source model f_θS
                 a1: Recalibrate output via g_recal(·; φ)
                 a2: Adapt model via target fine-tuning / balanced stacking f_θadapt
                               |
                               v
               [Selected Deployed Model f*]
                               |
                               v
[Level 2: Instance-Level Policy (Patient-Level Selective Prediction)]
        Input: Target patient x_i, Deployed model f*
                               |
            [Step 2.1: Dual Uncertainty Estimation]
            - Ambiguity Uncertainty: u_amb(x_i) = |f*(x_i) - 0.5|
            - Novelty Uncertainty: u_nov(x_i) = Mahalanobis distance D_M(x_i)
                               |
            [Step 2.2: Dual-Gated Reject Option r(x_i)]
            IF (u_amb(x_i) < τ_amb) OR (u_nov(x_i) > τ_nov):
                 r(x_i) = 0  --> ABSTAIN (Defer to Clinician / Order Lab Test)
            ELSE:
                 r(x_i) = 1  --> PREDICT (Output Calibrated Diabetes Risk p*(x_i))
```

---

## 4. Mathematical Formulation & Objectives

### 4.1 Population-Level Objective: Minimal Complexity Model Maintenance
Let $a \in \{a_0, a_1, a_2\}$ denote the model updating action:
* $a_0$ (**Retain**): Use $f^*(x) = f_{\theta_S}(x)$ directly. (Parameter complexity: $\Delta k = 0$).
* $a_1$ (**Recalibrate**): Use $f^*(x) = g_{\text{recal}}(f_{\theta_S}(x); \phi)$, where $g_{\text{recal}}$ is a 2-parameter logistic/Beta recalibrator:
  $$\text{logit}(f^*(x)) = \alpha + \beta \cdot \text{logit}(f_{\theta_S}(x))$$
  optimized over $\mathcal{L}_T$:
  $$\min_{\alpha, \beta} \sum_{(x_k, y_k) \in \mathcal{L}_T} \ell_{\text{BCE}}\left(\sigma(\alpha + \beta \cdot \text{logit}(f_{\theta_S}(x_k))), y_k\right) + \lambda (\beta - 1)^2$$
  (Parameter complexity: $\Delta k = 2$).
* $a_2$ (**Adapt**): Train a target-adapted model $f_{\theta_{\text{adapt}}}$ combining source knowledge and target supervision. For tabular GBDT (XGBoost/LightGBM), this is accomplished via **Residual Tree Boosting** or **Target Stacking**:
  $$f_{\theta_{\text{adapt}}}(x) = \sigma\left( \text{logit}(f^*(x; a_1)) + h_{\psi}(x) \right)$$
  where $h_{\psi}$ is a constrained, shallow tree ensemble trained on $\mathcal{L}_T$ with strong $L_2$ shrinkage to prevent overfitting. (Parameter complexity: $\Delta k = K_{\text{trees}}$).

#### Action Selection Criterion:
The population policy chooses action $\pi_{\text{pop}} \in \{a_0, a_1, a_2\}$ via **Regularized Out-of-Sample Reliability**:
$$\pi_{\text{pop}} = \arg\min_{a \in \{a_0, a_1, a_2\}} \left[ \widehat{\text{Brier}}(\mathcal{L}_T; a) + \gamma_1 \cdot \widehat{\text{ECE}}(\mathcal{L}_T; a) + \gamma_2 \cdot \text{Complexity}(a) \right]$$
where $\widehat{\text{Brier}}$ and $\widehat{\text{ECE}}$ are computed via out-of-fold cross-validation on $\mathcal{L}_T$, and $\text{Complexity}(a)$ penalizes unnecessary parameter estimation when $B$ is small, strictly following Steyerberg's principle of parsimony.

### 4.2 Active Label Acquisition Criterion
To select the budget $B$ from the unlabelled target pool $\mathcal{U}_T$, we formulate an **Uncertainty-Weighted Feature Density Acquisition**:
For each candidate $x \in \mathcal{U}_T$, we define the acquisition score:
$$\alpha(x) = \underbrace{H\left(f_{\theta_S}(x)\right)}_{\text{Predictive Entropy}} \times \underbrace{\frac{1}{k} \sum_{x' \in \mathcal{N}_k(x)} \exp\left(-\frac{\|x - x'\|^2}{2\sigma^2}\right)}_{\text{Target Feature Density}}$$
where:
$$H(p) = -p \log_2(p) - (1-p) \log_2(1-p)$$
The set $\mathcal{L}_T$ is constructed iteratively via $k$-means++ facility location on the top candidate quantiles, guaranteeing that selected instances are both close to the decision boundary and representative of high-density target subpopulations.

### 4.3 Instance-Level Objective: Dual-Threshold Selective Risk
Given the deployed model $f^*$, for an incoming test patient $x$, the rejector $r(x) \in \{0, 1\}$ makes an abstention decision based on two distinct clinical failure modes:

1. **Ambiguity Rejection (Aleatoric Boundary Uncertainty):**
   $$u_{\text{amb}}(x) = 1 - 2 \cdot |f^*(x) - 0.5| \in [0, 1]$$
   High values indicate the patient's predicted risk is near the clinical threshold of maximum diagnostic ambiguity ($p \approx 0.5$).
2. **Novelty Rejection (Epistemic Out-of-Distribution Distance):**
   $$u_{\text{nov}}(x) = \min_{c \in \{0, 1\}} (x - \mu_c^T)^T \Sigma_T^{-1} (x - \mu_c^T)$$
   where $\mu_c^T, \Sigma_T$ are the class-conditional mean and pooled covariance estimated on $\mathcal{L}_T \cup \mathcal{U}_T$ (shrinkage Mahalanobis distance). High values indicate covariate patterns unrepresented in the adaptation data.

#### The Selective Decision Rule:
$$r(x) = \mathbb{I}\left( u_{\text{amb}}(x) \le \tau_{\text{amb}} \;\land\; u_{\text{nov}}(x) \le \tau_{\text{nov}} \right)$$
If $r(x) = 1$, the model outputs risk estimate $\hat{p} = f^*(x)$.  
If $r(x) = 0$, the model abstains and outputs an alert flag $\bot$ directing the patient to a confirmatory diagnostic pathway.

#### Threshold Optimization:
Given a clinical risk ceiling $\epsilon_{\text{target}}$ (maximum acceptable error rate on covered patients), thresholds are selected on held-out target validation folds to solve:
$$\max_{\tau_{\text{amb}}, \tau_{\text{nov}}} \text{Coverage}(r) = \mathbb{E}_{x \sim P_T}[r(x)] \quad \text{subject to} \quad \mathcal{R}_{\text{sel}}(f^*, r) \le \epsilon_{\text{target}}$$
where selective risk is defined as:
$$\mathcal{R}_{\text{sel}}(f^*, r) = \frac{\mathbb{E}_{(x, y) \sim P_T}[\ell(f^*(x), y) \cdot r(x)]}{\mathbb{E}_{x \sim P_T}[r(x)]}$$

---

## 5. Detailed Pseudocode

### Algorithm 1: RAMP-Diabetes Workflow

```python
"""
Algorithm: RAMP-Diabetes
Inputs:
    D_S: Source dataset {(x_i, y_i)} (e.g. NHANES)
    U_T: Unlabelled target cohort {x_j} (e.g. BRFSS)
    B: Target annotation budget (integer, e.g. 100)
    C_target: Target error ceiling for selective prediction
Outputs:
    f_star: Deployed risk prediction model
    r_star: Calibrated reject option function
"""

def RAMP_Diabetes_Train(D_S, U_T, B, C_target):
    # Step 1: Train Base Source Model (GBDT / Logistic Regression)
    f_base = Train_Base_Model(D_S)
    
    # Step 2: Compute Feature Density & Ambiguity on Target Pool U_T
    p_preds = f_base.predict_proba(U_T)
    entropy_scores = Binary_Entropy(p_preds)
    density_scores = Kernel_Density_Estimate(U_T)
    acquisition_scores = entropy_scores * density_scores
    
    # Step 3: Active Selection of Budget B
    candidate_indices = Top_Quantile_Indices(acquisition_scores, quantile=0.30)
    selected_indices = KMeans_Facility_Location(U_T[candidate_indices], k=B)
    
    # Query Target Labels for Budget B
    L_T = Query_Target_Labels(U_T[selected_indices])
    
    # Step 4: Evaluate Candidate Updating Actions via 5-Fold Stratified CV on L_T
    # Action a0: Model Retention
    score_a0 = Evaluate_CV_Reliability(f_base, L_T, action="retain")
    
    # Action a1: Logistic / Beta Recalibration
    f_recal = Fit_Recalibrator(f_base, L_T)
    score_a1 = Evaluate_CV_Reliability(f_recal, L_T, action="recalibrate")
    
    # Action a2: Residual Target Adaptation (Constrained Tree Stacking)
    f_adapt = Fit_Residual_Adaptation(f_recal, L_T, shrinkage=0.05, max_depth=2)
    score_a2 = Evaluate_CV_Reliability(f_adapt, L_T, action="adapt")
    
    # Step 5: Select Population Model Based on Regularized Brier + ECE
    best_action = ArgMin([score_a0, score_a1, score_a2])
    if best_action == 0:
        f_star = f_base
    elif best_action == 1:
        f_star = f_recal
    else:
        f_star = f_adapt
        
    # Step 6: Calibrate Dual Reject Thresholds on L_T
    tau_amb, tau_nov = Calibrate_Dual_Thresholds(
        f_star, L_T, U_T, target_risk_ceiling=C_target
    )
    
    r_star = lambda x: (
        (Compute_Ambiguity(f_star, x) <= tau_amb) and 
        (Compute_Novelty(x, U_T) <= tau_nov)
    )
    
    return f_star, r_star


def RAMP_Diabetes_Inference(x_new, f_star, r_star):
    # Step 7: Patient-Level Inference
    if r_star(x_new):
        risk_probability = f_star.predict_proba(x_new)
        return {"decision": "PREDICT", "risk": risk_probability, "flag": "RELIABLE"}
    else:
        ambiguity_val = Compute_Ambiguity(f_star, x_new)
        novelty_val = Compute_Novelty(x_new)
        reason = "BOUNDARY_AMBIGUITY" if ambiguity_val > tau_amb else "OUT_OF_DISTRIBUTION_NOVELTY"
        return {"decision": "ABSTAIN", "risk": None, "flag": "DEFERRED", "reason": reason}
```

---

## 6. Computational Complexity Analysis

1. **Base Model Training:** $O(N_S \cdot d \cdot K_{\text{trees}} \cdot \text{depth})$. For NHANES ($N_S \approx 15,000, d \approx 12$), training an XGBoost ensemble requires $< 2$ seconds on modern CPU/GPU.
2. **Active Target Query Selection:**
   * Entropy computation on $U_T$: $O(N_T)$.
   * Kernel density estimation: $O(N_T \cdot k_{\text{neighbors}} \cdot d)$ using KD-tree/ball-tree index.
   * $k$-means++ selection of budget $B$: $O(B \cdot M \cdot d)$ where $M$ is candidate subset size ($M \approx 0.3 N_T$). For $N_T = 100,000$ and $B = 100$, execution requires $< 5$ seconds.
3. **Model Maintenance Fitting:**
   * Recalibration ($a_1$): Fitting 2 logistic parameters via BFGS/Newton-Raphson on $B$ instances: $O(B)$, practically instantaneous ($< 10$ milliseconds).
   * Residual Adaptation ($a_2$): Shallow tree fitting on $B \le 200$ instances: $< 50$ milliseconds.
4. **Test-Time Inference:**
   * Tree prediction + recalibration: $O(K_{\text{trees}} \cdot \text{depth}) \approx 10^{-4}$ seconds per patient.
   * Mahalanobis distance calculation: $O(d^2)$ vector-matrix multiplication.
   * Total latency per test instance is $< 1$ millisecond, fully compatible with real-time electronic health record deployment or mobile health survey apps.

---

## 7. Failure Conditions & Methodological Limitations

1. **Extreme Covariate Non-Overlap (Zero Overlap Support):** If the target population contains individuals outside the source feature support (e.g., extreme age groups or biomarker values never seen in training), the novelty rejector will correctly trigger abstention ($r(x) = 0$). However, if the *entire* target population exhibits non-overlap, coverage collapses to $\text{Cov}(r) = 0\%$. RAMP-Diabetes fails gracefully by abstaining rather than making hazardous predictions, but it cannot deliver screening utility without an expanded training domain.
2. **Pathological Label Budget ($B < 15$ Events):** When target events in $\mathcal{L}_T$ are fewer than 10-15, even two-parameter logistic recalibration ($a_1$) suffers from high sampling variance (small sample bias), causing the policy to default to $a_0$ (retention) or exhibit unstable calibration slopes.
3. **Survey Feature Measurement Incompatibility:** If target survey questions define predictors differently from the source survey (e.g., different definitions of physical activity or smoking frequency), covariate alignment degrades. Predictors must be harmonized via strict semantic mapping before applying RAMP-Diabetes.
4. **Retrospective Evaluation Caveat:** RAMP-Diabetes is designed for observational retrospective evaluation (NHANES to BRFSS) and does not replace prospective randomized clinical trials or regulatory approval.
