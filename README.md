# Auditing Shortcut Learning in Healthcare AI: A Controlled Cross-Hospital Simulation Using Random Forest and Logistic Regression

A controlled, reproducible Python benchmark comparing **Random Forest** and **Logistic Regression** under a cross-hospital spurious correlation (shortcut) shift.

> **Author:** Mohit Kumar Gupta (Roll No. 24035010162)  
> **Program:** B.Sc. (Honours) Data Science & Artificial Intelligence, IIT Guwahati (Trimester 7)

> **Note:** All experiments use **synthetic simulated clinical data**, not real patient records.

## Overview

Models are trained on `2,000` samples from a source hospital (`Hospital A`) where a discrete `Scanner Tag` confounder (`0 = Clinic`, `4 = ICU`) aligns with the binary disease label (`0 = Healthy`, `1 = Severe Pneumonia`) in **95%** of cases, alongside three noisy physiological biomarkers (`Lung Opacity`, `WBC Count`, `Respiration`). They are then evaluated on:

1. **In-Hospital Test Set** (`N = 500`, `95%` shortcut alignment)
2. **Cross-Hospital Audit Set** (`N = 500`, `10%` shortcut alignment)

## Reproduced Results

| Model | In-Hospital Accuracy | Cross-Hospital Audit | Accuracy Drop | Reliance Index |
|---|---:|---:|---:|---:|
| Random Forest (`n_estimators=100, max_depth=6`) | 94.4% | 18.6% | 75.8 pp | 0.671 |
| Logistic Regression (`L2`, default) | 94.0% | 24.4% | 69.6 pp | 0.588 |

**Analytical Invariant Bayes Optimum (3 biomarkers only):** `80.99%` (`Φ(√0.77)`).

## Repository Structure

```text
.
├── shortcut_learning_audit.py    # Seeded DGP, training, attribution & audit plots
├── figures/
│   ├── accuracy_comparison.png
│   ├── accuracy_drop.png
│   ├── audit_confusion_matrices.png
│   └── feature_importance_comparison.png
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run

```bash
python -m pip install -r requirements.txt
python shortcut_learning_audit.py
```

Running the script reproduces all printed metrics and regenerates the four plots (`seed = 42`).

## Key Takeaway

High in-hospital accuracy (`94%+`) masks catastrophic shortcut reliance under distribution shift. While both classifiers collapse below random chance when the shortcut flips, Random Forest degrades more sharply (`75.8 pp` vs. `69.6 pp`) due to greedy impurity splitting concentrating `72.99%` of Gini importance on `Scanner Tag`. Unscaled Logistic Regression coefficient shares (`34.67%`) can also visually understate shortcut dominance because `Scanner Tag` spans `{0, 4}` (`4 × 1.576 = 6.304` log-odds swing).
