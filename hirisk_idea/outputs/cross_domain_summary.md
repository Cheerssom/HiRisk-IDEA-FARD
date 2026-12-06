# HiRisk-IDEA Cross-Domain Experimental Summary

## 1. Main Predictive, Calibration & Fairness Comparison

| Domain | Model | n_train / n_test | Acc ↑ | Macro-F1 ↑ | AUROC ↑ | ECE ↓ | DPD ↓ | EOD ↓ | ProxyR ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Finance (`german_credit`) | LogisticRegression (Supervised) | 120 / 150 | 0.707 | 0.641 | 0.719 | 0.102 | 0.150 | 0.107 | 0.220 |
| Finance (`german_credit`) | BlackBox LLM (Qwen4-35B-A3B) | 120 / 150 | 0.500 | 0.499 | 0.641 | 0.304 | 0.087 | 0.127 | 0.141 |
| Finance (`german_credit`) | Vanilla IDEA (Raw) | 120 / 150 | 0.693 | 0.495 | 0.669 | 0.068 | 0.067 | 0.060 | 0.218 |
| Finance (`german_credit`) | Vanilla IDEA + Direct Zero | 120 / 150 | 0.693 | 0.481 | 0.666 | 0.044 | 0.058 | 0.101 | 0.166 |
| Finance (`german_credit`) | HiRisk-IDEA (Mixed Raw) | 120 / 150 | 0.760 | 0.658 | 0.731 | 0.093 | 0.035 | 0.042 | 0.166 |
| Finance (`german_credit`) | HiRisk-IDEA + Ortho Debias | 120 / 150 | 0.760 | 0.658 | 0.726 | 0.083 | 0.035 | 0.042 | 0.131 |
| Healthcare (`heart_disease`) | LogisticRegression (Supervised) | 100 / 65 | 0.862 | 0.861 | 0.922 | 0.076 | 0.376 | 0.286 | 0.378 |
| Healthcare (`heart_disease`) | BlackBox LLM (Qwen4-35B-A3B) | 100 / 65 | 0.738 | 0.737 | 0.827 | 0.116 | 0.206 | 0.095 | 0.220 |
| Healthcare (`heart_disease`) | Vanilla IDEA (Raw) | 100 / 65 | 0.862 | 0.860 | 0.905 | 0.207 | 0.330 | 0.238 | 0.369 |
| Healthcare (`heart_disease`) | Vanilla IDEA + Direct Zero | 100 / 65 | 0.754 | 0.736 | 0.900 | 0.205 | 0.080 | 0.355 | 0.174 |
| Healthcare (`heart_disease`) | HiRisk-IDEA (Mixed Raw) | 100 / 65 | 0.877 | 0.875 | 0.901 | 0.199 | 0.307 | 0.190 | 0.344 |
| Healthcare (`heart_disease`) | HiRisk-IDEA + Ortho Debias | 100 / 65 | 0.815 | 0.810 | 0.896 | 0.154 | 0.216 | 0.190 | 0.199 |
| Law (`compas`) | LogisticRegression (Supervised) | 150 / 200 | 0.610 | 0.603 | 0.646 | 0.134 | 0.285 | 0.342 | 0.388 |
| Law (`compas`) | BlackBox LLM (Qwen4-35B-A3B) | 150 / 200 | 0.580 | 0.574 | 0.647 | 0.111 | 0.199 | 0.201 | 0.278 |
| Law (`compas`) | Vanilla IDEA (Raw) | 150 / 200 | 0.670 | 0.663 | 0.681 | 0.094 | 0.465 | 0.480 | 0.462 |
| Law (`compas`) | Vanilla IDEA + Direct Zero | 150 / 200 | 0.630 | 0.607 | 0.660 | 0.059 | 0.240 | 0.221 | 0.263 |
| Law (`compas`) | HiRisk-IDEA (Mixed Raw) | 150 / 200 | 0.675 | 0.666 | 0.707 | 0.082 | 0.409 | 0.398 | 0.456 |
| Law (`compas`) | HiRisk-IDEA + Ortho Debias | 150 / 200 | 0.660 | 0.650 | 0.698 | 0.070 | 0.235 | 0.224 | 0.359 |

## 2. Counterfactual Invariance & Split Conformal Gate

| Domain | Vanilla Zero Flip Diff | HiRisk Ortho Flip Diff | α=0.10 Coverage | α=0.10 Abstain | Base Acc → Selective Acc (α=0.10) | AURC ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Finance (`german_credit`) | 0.00000000 | 0.00000000 | 0.893 | 0.413 | 0.760 → 0.818 | 0.153 |
| Healthcare (`heart_disease`) | 0.00000000 | 0.00000000 | 0.892 | 0.154 | 0.815 → 0.873 | 0.069 |
| Law (`compas`) | 0.00000000 | 0.00000000 | 0.915 | 0.640 | 0.660 → 0.764 | 0.245 |
