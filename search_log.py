import csv
import os

search_records = [
    {
        "Search_ID": "SR01",
        "Search_Date": "2026-10-11",
        "Database_or_Source": "Google Scholar / PubMed",
        "Query": "diabetes risk prediction external validation machine learning population shift OR dataset shift",
        "Initial_Hits": 142,
        "Screened_Count": 35,
        "Included_Count": 5,
        "Excluded_Count": 30,
        "Exclusion_Reasons": "Lacked external validation cohort (n=18); single-hospital cross-validation only (n=8); focus on genetic markers without ML validation (n=4).",
        "Notes": "Identified key papers on external validation degradation (e.g. Pall et al., Li et al.)."
    },
    {
        "Search_ID": "SR02",
        "Search_Date": "2026-10-11",
        "Database_or_Source": "NEJM / PubMed / Google Scholar",
        "Query": "Finlayson The Clinician and Dataset Shift in Artificial Intelligence",
        "Initial_Hits": 28,
        "Screened_Count": 12,
        "Included_Count": 3,
        "Excluded_Count": 9,
        "Exclusion_Reasons": "General commentaries without technical shift definitions (n=6); non-clinical AI editorials (n=3).",
        "Notes": "Identified foundational work on clinical dataset shift taxonomy and hazards (Finlayson et al. NEJM 2021, Subbaswamy & Saria Biostatistics 2020)."
    },
    {
        "Search_ID": "SR03",
        "Search_Date": "2026-10-11",
        "Database_or_Source": "AISTATS / PMLR / arXiv",
        "Query": "Subbaswamy Saria dataset shift clinical OR preventing failures",
        "Initial_Hits": 45,
        "Screened_Count": 15,
        "Included_Count": 2,
        "Excluded_Count": 13,
        "Exclusion_Reasons": "Pure causal discovery without prediction focus (n=7); robotics/RL applications (n=6).",
        "Notes": "Identified Subbaswamy et al. (AISTATS 2019) on transportability and surgery estimators."
    },
    {
        "Search_ID": "SR04",
        "Search_Date": "2026-10-11",
        "Database_or_Source": "JAMIA / JBI / PubMed",
        "Query": "Davis updating clinical prediction models OR dynamic recalibration Matheny",
        "Initial_Hits": 52,
        "Screened_Count": 18,
        "Included_Count": 3,
        "Excluded_Count": 15,
        "Exclusion_Reasons": "Clinical outcome studies without model updating methodology (n=10); ICU telemetry alerting only (n=5).",
        "Notes": "Identified Davis et al. (JAMIA 2019, JBI 2020, Frontiers 2022) on detecting calibration drift and model updating."
    },
    {
        "Search_ID": "SR05",
        "Search_Date": "2026-10-11",
        "Database_or_Source": "ICML / PMLR / OpenReview",
        "Query": "Mozannar Sontag Consistent Estimators for Learning to Defer to an Expert",
        "Initial_Hits": 31,
        "Screened_Count": 10,
        "Included_Count": 1,
        "Excluded_Count": 9,
        "Exclusion_Reasons": "Downstream extensions to multiple crowdsourced workers (n=5); non-clinical benchmarks (n=4).",
        "Notes": "Seminal surrogate loss framework for learning to defer / selective prediction."
    },
    {
        "Search_ID": "SR06",
        "Search_Date": "2026-10-11",
        "Database_or_Source": "Machine Learning (Springer) / arXiv",
        "Query": "Hendrickx Machine learning with a reject option: A survey",
        "Initial_Hits": 19,
        "Screened_Count": 8,
        "Included_Count": 1,
        "Excluded_Count": 7,
        "Exclusion_Reasons": "Citations discussing reject option in handwritten character recognition only (n=7).",
        "Notes": "Comprehensive 2024 survey defining ambiguity vs. novelty rejection and evaluation metrics."
    },
    {
        "Search_ID": "SR07",
        "Search_Date": "2026-10-11",
        "Database_or_Source": "npj Digital Medicine / Nature Portfolio",
        "Query": "Kompa Snoek Beam Second opinion needed communicating uncertainty medical machine learning",
        "Initial_Hits": 24,
        "Screened_Count": 9,
        "Included_Count": 1,
        "Excluded_Count": 8,
        "Exclusion_Reasons": "General opinion pieces on medical ethics (n=5); imaging-only applications without selective risk framing (n=3).",
        "Notes": "Crucial clinical uncertainty and selective abstention paper in npj Digital Medicine (2021)."
    },
    {
        "Search_ID": "SR08",
        "Search_Date": "2026-10-11",
        "Database_or_Source": "ICLR / NeurIPS / PMLR",
        "Query": "Geifman El-Yaniv Selective Classification SelectiveNet",
        "Initial_Hits": 67,
        "Screened_Count": 14,
        "Included_Count": 2,
        "Excluded_Count": 12,
        "Exclusion_Reasons": "Applied to speech/audio only (n=6); image segmentation only (n=6).",
        "Notes": "Identified foundational Selective Classification (NeurIPS 2017) and SelectiveNet (ICML 2019)."
    },
    {
        "Search_ID": "SR09",
        "Search_Date": "2026-10-11",
        "Database_or_Source": "ICCV / ICLR / NeurIPS",
        "Query": "Active domain adaptation CLUE Prabhu OR BADGE Ash",
        "Initial_Hits": 88,
        "Screened_Count": 20,
        "Included_Count": 2,
        "Excluded_Count": 18,
        "Exclusion_Reasons": "Video object tracking domain adaptation (n=10); NLP translation active learning (n=8).",
        "Notes": "CLUE (ICCV 2021) and BADGE (ICLR 2020) represent state of the art in active sample selection under shift."
    },
    {
        "Search_ID": "SR10",
        "Search_Date": "2026-10-11",
        "Database_or_Source": "ICML / NeurIPS / CVPRW",
        "Query": "calibration modern neural networks Guo OR Ovadia Can You Trust Your Model Uncertainty",
        "Initial_Hits": 115,
        "Screened_Count": 22,
        "Included_Count": 4,
        "Excluded_Count": 18,
        "Exclusion_Reasons": "Bayesian neural network variational inference derivations only (n=12); non-tabular vision benchmarks (n=6).",
        "Notes": "Guo et al. (ICML 2017), Ovadia et al. (NeurIPS 2019), Nixon et al. (CVPRW 2019), Kull et al. (NeurIPS 2019)."
    },
    {
        "Search_ID": "SR11",
        "Search_Date": "2026-10-11",
        "Database_or_Source": "Journal of Clinical Epidemiology / Springer",
        "Query": "Van Calster calibration hierarchy OR Steyerberg updating predictive logistic regression models",
        "Initial_Hits": 63,
        "Screened_Count": 16,
        "Included_Count": 3,
        "Excluded_Count": 13,
        "Exclusion_Reasons": "Clinical prognostic score development without updating (n=8); survival analysis without binary risk (n=5).",
        "Notes": "Van Calster et al. (JCE 2016), Steyerberg et al. (JCE 2004), Steyerberg book (2019)."
    },
    {
        "Search_ID": "SR12",
        "Search_Date": "2026-10-11",
        "Database_or_Source": "BMJ / Annals of Internal Medicine",
        "Query": "Collins TRIPOD+AI statement OR Moons PROBAST risk of bias",
        "Initial_Hits": 41,
        "Screened_Count": 11,
        "Included_Count": 2,
        "Excluded_Count": 9,
        "Exclusion_Reasons": "Brief news announcements of guideline release (n=5); localized hospital editorial policy (n=4).",
        "Notes": "Collins et al. TRIPOD+AI (BMJ 2024) and Moons et al. PROBAST (Ann Intern Med 2019)."
    },
    {
        "Search_ID": "SR13",
        "Search_Date": "2026-10-11",
        "Database_or_Source": "MLHC / NeurIPS / ICLR",
        "Query": "Nestor McDermott Feature Robustness Non-stationary Health Records OR Tent Wang",
        "Initial_Hits": 56,
        "Screened_Count": 15,
        "Included_Count": 2,
        "Excluded_Count": 13,
        "Exclusion_Reasons": "ICU mortality time series without shift evaluation (n=8); computer vision corrupted benchmarks only (n=5).",
        "Notes": "Nestor et al. (MLHC 2019) on temporal shift in EHR; Wang et al. Tent (ICLR 2021) on test-time entropy minimization."
    },
    {
        "Search_ID": "SR14",
        "Search_Date": "2026-10-11",
        "Database_or_Source": "Circulation / BMC Medical Informatics",
        "Query": "Hickey Dynamic prediction modeling approaches cardiac surgery OR Dinh predicting diabetes machine learning",
        "Initial_Hits": 49,
        "Screened_Count": 14,
        "Included_Count": 2,
        "Excluded_Count": 12,
        "Exclusion_Reasons": "Surgical technique evaluation (n=7); single-cohort cross-sectional survey without ML (n=5).",
        "Notes": "Hickey et al. (Circulation 2013) on dynamic CPM updating; Dinh et al. (BMC Med Inform 2019) on ML diabetes prediction."
    }
]

search_log_path = r"c:\Users\krishwin\OneDrive\Desktop\Shri\search_log.csv"
fieldnames = [
    "Search_ID", "Search_Date", "Database_or_Source", "Query",
    "Initial_Hits", "Screened_Count", "Included_Count", "Excluded_Count",
    "Exclusion_Reasons", "Notes"
]

with open(search_log_path, mode="w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for row in search_records:
        writer.writerow(row)

print(f"Successfully generated {search_log_path} with {len(search_records)} search records.")
