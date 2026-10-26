# RAMP-Diabetes: Literature Review and Research Proposal (Overleaf Project)

**Working Title:** Reliability-Aware Adaptation of Diabetes Risk Prediction Models Under Population Shift and Limited Target Labels  
**Author:** Shriharini S. S. (RAMP-Diabetes Working Group)  
**Date:** October 2026  
**Format:** Modular, Overleaf-Compatible LaTeX Project

---

## 1. Project Directory Manifest

```
latex_project/
├── main.tex                    # Master LaTeX document
├── references.bib              # Verified BibTeX bibliography (34 entries)
├── sections/                   # Modular section files
│   ├── abstract.tex            # Abstract and keywords
│   ├── introduction.tex        # Section 1: Introduction and clinical motivation
│   ├── search_methodology.tex  # Section 2: Scoping search methodology and screening
│   ├── diabetes_ml.tex         # Section 3: Diabetes risk prediction using ML
│   ├── dataset_shift.tex       # Section 4: Dataset shift taxonomy & external validation
│   ├── domain_adaptation.tex   # Section 5: Domain adaptation & few-shot learning
│   ├── active_learning.tex     # Section 6: Active learning & label-efficient querying
│   ├── calibration.tex         # Section 7: Uncertainty estimation & probability calibration
│   ├── selective_prediction.tex# Section 8: Selective prediction & reject-option methods
│   ├── critical_comparison.tex # Section 9: Cross-disciplinary comparison table
│   ├── research_gap.tex        # Section 10: Research gap analysis & hypotheses
│   ├── proposed_methodology.tex# Section 11 & 12: Technical architecture & experimental design
│   ├── limitations.tex         # Section 13: Limitations, fairness, and ethical considerations
│   └── conclusion.tex          # Section 14: Conclusion and next research steps
├── figures/                    # Vector graphics and TikZ sources
│   ├── conceptual_framework.tex# TikZ diagram: Conceptual relationship diagram
│   └── methodology_flowchart.tex# TikZ diagram: Bi-level decision flowchart
└── README.md                   # This instruction and compilation guide
```

---

## 2. Overleaf Compilation Instructions

This project is configured for immediate, single-click compilation on **Overleaf**:

1. **Upload to Overleaf:**
   * Download the packaged `ramp_diabetes_overleaf_project.zip` file.
   * On Overleaf, select **"New Project" $\to$ "Upload Project"** and select the ZIP file.
2. **Compiler Configuration:**
   * Main Document: `main.tex` (set by default).
   * TeX Engine: **pdfLaTeX** (default) or **XeLaTeX**.
   * TeX Live Version: Any modern version (2020 through 2026).
3. **Compilation:**
   * Click **Recompile**.
   * The document automatically handles TikZ vector rendering and compiles clean numeric citations via `natbib` and `unsrtnat`.

---

## 3. Local Compilation Instructions

If compiling locally on a system with TeX Live or MiKTeX:

```bash
# Using latexmk (recommended)
latexmk -pdf main.tex

# Or standard four-pass compilation:
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

---

## 4. Package Dependencies

All packages used are standard, universally available packages in standard TeX distributions:
* `geometry`, `inputenc`, `fontenc`, `lmodern`, `microtype`
* `amsmath`, `amssymb`, `amsfonts`, `amsthm`
* `booktabs`, `multirow`, `makecell`, `graphicx`, `subcaption`
* `tikz` (libraries: `shapes.geometric`, `arrows.meta`, `positioning`, `calc`)
* `natbib` (numeric citation style)
* `xcolor`, `hyperref`, `cleveref`

---

## 5. Academic Integrity Statement

* All 34 bibliographic entries in `references.bib` correspond to real, independently verified publications.
* No experimental results have been fabricated; RAMP-Diabetes is explicitly framed as an unvalidated technical proposal and empirical experimental design.
