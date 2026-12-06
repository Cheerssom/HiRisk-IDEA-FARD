# External SOTA v3 Benchmark: TabPFN v2 + Disjoint Folktables ACSIncome (Zero New LLM API Calls)

Verified `cache_entries = 1459` (zero new LLM queries).

## 1. Existing 3 Domains: TabPFN-v2 & TabPFN-v2-CF0 vs. EBM-CF0, Fairlearn-EG & FARD v2

| Domain | Model | CF Max Δp | Acc ↑ | Macro-F1 ↑ | AUROC ↑ | ECE ↓ | DPD ↓ | EOD ↓ | AURC ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Finance (`german_credit`) | EBM-CF0 (Glass-Box SOTA, Drop-S +Cal/t*) | 0.0000 | 0.652±0.029 | 0.625±0.014 | 0.704±0.020 | 0.076±0.010 | 0.140±0.035 | 0.118±0.020 | 0.194±0.016 |
| Finance (`german_credit`) | Fairlearn-EG (LightGBM, DP<=0.10, CF=0) | 0.0000 | 0.709±0.020 | 0.603±0.110 | 0.645±0.029 | 0.049±0.011 | 0.122±0.116 | 0.146±0.119 | 0.220±0.028 |
| Finance (`german_credit`) | TabPFN-v2 (+Cal/t*) | 0.0838 | 0.625±0.040 | 0.608±0.030 | 0.713±0.026 | 0.072±0.030 | 0.252±0.068 | 0.245±0.046 | 0.217±0.030 |
| Finance (`german_credit`) | TabPFN-v2-CF0 (Drop-S +Cal/t*) | 0.0000 | 0.639±0.051 | 0.605±0.027 | 0.711±0.023 | 0.087±0.041 | 0.187±0.050 | 0.210±0.069 | 0.211±0.023 |
| Finance (`german_credit`) | HiRisk-IDEA v3 (Adaptive + Aligned-Fair) | 0.0000 | 0.658±0.046 | 0.631±0.024 | 0.740±0.005 | 0.077±0.010 | 0.095±0.060 | 0.084±0.054 | 0.175±0.021 |
| Finance (`german_credit`) | HiRisk-IDEA-FARD v1 | 0.0000 | 0.665±0.039 | 0.633±0.022 | 0.737±0.006 | 0.086±0.018 | 0.091±0.054 | 0.090±0.039 | 0.168±0.012 |
| Finance (`german_credit`) | HiRisk-IDEA-FARD v2 (GAM + EB-Shrink, Std Conf) | 0.0000 | 0.666±0.036 | 0.635±0.019 | 0.738±0.006 | 0.085±0.018 | 0.089±0.056 | 0.096±0.040 | 0.167±0.010 |
| Healthcare (`heart_disease`) | EBM-CF0 (Glass-Box SOTA, Drop-S +Cal/t*) | 0.0000 | 0.822±0.033 | 0.820±0.033 | 0.915±0.037 | 0.182±0.052 | 0.173±0.112 | 0.193±0.077 | 0.062±0.021 |
| Healthcare (`heart_disease`) | Fairlearn-EG (LightGBM, DP<=0.10, CF=0) | 0.0000 | 0.833±0.039 | 0.831±0.040 | 0.864±0.030 | 0.145±0.063 | 0.205±0.117 | 0.181±0.085 | 0.134±0.047 |
| Healthcare (`heart_disease`) | TabPFN-v2 (+Cal/t*) | 0.3343 | 0.760±0.083 | 0.732±0.105 | 0.920±0.019 | 0.134±0.028 | 0.298±0.088 | 0.340±0.161 | 0.119±0.049 |
| Healthcare (`heart_disease`) | TabPFN-v2-CF0 (Drop-S +Cal/t*) | 0.0000 | 0.815±0.030 | 0.810±0.032 | 0.925±0.025 | 0.124±0.017 | 0.194±0.132 | 0.203±0.084 | 0.082±0.027 |
| Healthcare (`heart_disease`) | HiRisk-IDEA v3 (Adaptive + Aligned-Fair) | 0.0000 | 0.793±0.028 | 0.792±0.027 | 0.885±0.016 | 0.135±0.023 | 0.186±0.029 | 0.067±0.040 | 0.107±0.028 |
| Healthcare (`heart_disease`) | HiRisk-IDEA-FARD v1 | 0.0000 | 0.771±0.035 | 0.770±0.036 | 0.888±0.015 | 0.132±0.032 | 0.149±0.049 | 0.087±0.041 | 0.107±0.037 |
| Healthcare (`heart_disease`) | HiRisk-IDEA-FARD v2 (GAM + EB-Shrink, Std Conf) | 0.0000 | 0.785±0.027 | 0.785±0.027 | 0.887±0.016 | 0.132±0.032 | 0.161±0.039 | 0.067±0.023 | 0.105±0.034 |
| Law (`compas`) | EBM-CF0 (Glass-Box SOTA, Drop-S +Cal/t*) | 0.0000 | 0.608±0.016 | 0.602±0.021 | 0.646±0.008 | 0.055±0.022 | 0.194±0.045 | 0.224±0.059 | 0.335±0.031 |
| Law (`compas`) | Fairlearn-EG (LightGBM, DP<=0.10, CF=0) | 0.0000 | 0.636±0.019 | 0.625±0.023 | 0.626±0.022 | 0.027±0.015 | 0.246±0.029 | 0.229±0.040 | 0.320±0.020 |
| Law (`compas`) | TabPFN-v2 (+Cal/t*) | 0.0921 | 0.631±0.017 | 0.623±0.010 | 0.691±0.011 | 0.058±0.043 | 0.265±0.043 | 0.266±0.032 | 0.305±0.032 |
| Law (`compas`) | TabPFN-v2-CF0 (Drop-S +Cal/t*) | 0.0000 | 0.624±0.009 | 0.621±0.009 | 0.682±0.013 | 0.048±0.035 | 0.257±0.025 | 0.272±0.074 | 0.311±0.037 |
| Law (`compas`) | HiRisk-IDEA v3 (Adaptive + Aligned-Fair) | 0.0000 | 0.636±0.013 | 0.633±0.010 | 0.680±0.008 | 0.074±0.009 | 0.275±0.022 | 0.256±0.033 | 0.279±0.011 |
| Law (`compas`) | HiRisk-IDEA-FARD v1 | 0.0000 | 0.629±0.020 | 0.625±0.015 | 0.676±0.006 | 0.076±0.007 | 0.279±0.021 | 0.261±0.030 | 0.280±0.019 |
| Law (`compas`) | HiRisk-IDEA-FARD v2 (GAM + EB-Shrink, Std Conf) | 0.0000 | 0.627±0.016 | 0.626±0.015 | 0.676±0.006 | 0.077±0.007 | 0.280±0.025 | 0.276±0.055 | 0.281±0.019 |

## 2. Part 1 Paired Tests: FARD v2 (Std Conf) vs. TabPFN-v2 / TabPFN-v2-CF0

| Domain | Baseline | AURC Δ (FARDv2−Base) | AURC Wins | p_ttest / p_perm(2s/1s) | AUROC Δ | p_ttest | DPD Δ | EOD Δ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Finance | TabPFN-v2 (+Cal/t*) | -0.04981 | 5/0/0 | 0.0271 / 0.0625 / 0.0312 | +0.02448 | 0.0847 | -0.16278 | -0.14844 |
| Finance | TabPFN-v2-CF0 (Drop-S +Cal/t*) | -0.04423 | 5/0/0 | 0.0193 / 0.0625 / 0.0312 | +0.02673 | 0.0336 | -0.09809 | -0.11418 |
| Healthcare | TabPFN-v2 (+Cal/t*) | -0.01343 | 3/0/2 | 0.3810 / 0.4375 / 0.2188 | -0.03333 | 0.0036 | -0.13728 | -0.27314 |
| Healthcare | TabPFN-v2-CF0 (Drop-S +Cal/t*) | +0.02351 | 0/0/5 | 0.0035 / 0.0625 / 1.0000 | -0.03787 | 0.0046 | -0.03285 | -0.13607 |
| Law | TabPFN-v2 (+Cal/t*) | -0.02466 | 3/0/2 | 0.2102 / 0.3750 / 0.1875 | -0.01472 | 0.0731 | +0.01498 | +0.00995 |
| Law | TabPFN-v2-CF0 (Drop-S +Cal/t*) | -0.03083 | 3/0/2 | 0.1579 / 0.2500 / 0.1250 | -0.00542 | 0.4676 | +0.02310 | +0.00384 |

## 3. Large-Scale Folktables ACSIncome (5 Disjoint Cohorts: N_tr=2,000, N_te=2,000 each = 20,000 individuals)

OOF-selected FARD v2 basis across cohorts: `[{'cohort': 0, 'seed': 42, 'basis_mode': 'additive_hinge'}, {'cohort': 1, 'seed': 43, 'basis_mode': 'additive_hinge'}, {'cohort': 2, 'seed': 44, 'basis_mode': 'additive_hinge'}, {'cohort': 3, 'seed': 45, 'basis_mode': 'additive_hinge'}, {'cohort': 4, 'seed': 46, 'basis_mode': 'additive_hinge'}]`

| Model | CF Max Δp | Acc ↑ | Macro-F1 ↑ | AUROC ↑ | ECE ↓ | DPD ↓ | EOD ↓ | AURC ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LogisticRegression (+Cal/t*) | 0.1662 | 0.774±0.008 | 0.770±0.007 | 0.861±0.006 | 0.024±0.007 | 0.125±0.017 | 0.070±0.016 | 0.099±0.005 |
| XGBoost (+Cal/t*) | 0.2397 | 0.779±0.006 | 0.774±0.006 | 0.866±0.006 | 0.029±0.006 | 0.096±0.022 | 0.038±0.014 | 0.093±0.004 |
| LightGBM (+Cal/t*) | 0.1903 | 0.778±0.009 | 0.774±0.009 | 0.863±0.005 | 0.027±0.002 | 0.084±0.021 | 0.029±0.014 | 0.095±0.004 |
| LightGBM-CF0 (Drop-S +Cal/t*) | 0.0000 | 0.775±0.007 | 0.770±0.008 | 0.861±0.006 | 0.031±0.008 | 0.032±0.023 | 0.045±0.026 | 0.097±0.004 |
| CatBoost (+Cal/t*) | 0.1552 | 0.781±0.006 | 0.776±0.006 | 0.867±0.005 | 0.028±0.007 | 0.094±0.028 | 0.044±0.028 | 0.092±0.004 |
| CatBoost-CF0 (Drop-S +Cal/t*) | 0.0000 | 0.779±0.007 | 0.773±0.009 | 0.863±0.006 | 0.030±0.006 | 0.039±0.017 | 0.033±0.014 | 0.095±0.005 |
| EBM-CF0 (Glass-Box SOTA, Drop-S +Cal/t*) | 0.0000 | 0.779±0.005 | 0.774±0.006 | 0.863±0.006 | 0.023±0.003 | 0.044±0.021 | 0.028±0.015 | 0.095±0.004 |
| Fairlearn-EG (LightGBM, DP<=0.10, CF=0) | 0.0000 | 0.775±0.008 | 0.765±0.009 | 0.763±0.009 | 0.022±0.011 | 0.032±0.018 | 0.042±0.020 | 0.213±0.012 |
| TabPFN-v2 (+Cal/t*) | 0.2396 | 0.781±0.010 | 0.776±0.009 | 0.868±0.006 | 0.022±0.006 | 0.109±0.027 | 0.058±0.026 | 0.091±0.005 |
| TabPFN-v2-CF0 (Drop-S +Cal/t*) | 0.0000 | 0.781±0.004 | 0.775±0.003 | 0.864±0.005 | 0.023±0.005 | 0.038±0.018 | 0.037±0.013 | 0.095±0.004 |
| HiRisk-IDEA-FARD v2 (Direct-Zero, Glass-Box CF=0) | 0.0000 | 0.778±0.004 | 0.770±0.006 | 0.859±0.006 | 0.024±0.004 | 0.025±0.017 | 0.046±0.010 | 0.100±0.005 |
| HiRisk-IDEA-FARD v2 (Aligned-Fair, Glass-Box CF=0) | 0.0000 | 0.777±0.003 | 0.772±0.003 | 0.859±0.005 | 0.022±0.007 | 0.036±0.012 | 0.044±0.009 | 0.100±0.004 |

## 4. ACSIncome 5-Disjoint-Cohort Paired Tests (Direct-Zero & Aligned-Fair vs. SOTA Baselines)

| FARD Variant | Baseline | AURC Δ | AURC Wins | p_ttest (AURC) | AUROC Δ | p_ttest (AUROC) | DPD Δ | p_ttest (DPD) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| direct_zero | TabPFN-v2-CF0 (Drop-S +Cal/t*) | +0.00492 | 0/0/5 | 0.0018 | -0.00462 | 0.0045 | -0.01302 | 0.0018 |
| direct_zero | TabPFN-v2 (+Cal/t*) | +0.00812 | 0/0/5 | 0.0022 | -0.00886 | 0.0035 | -0.08425 | 0.0002 |
| direct_zero | EBM-CF0 (Glass-Box SOTA, Drop-S +Cal/t*) | +0.00412 | 0/0/5 | 0.0015 | -0.00368 | 0.0015 | -0.01892 | 0.0188 |
| direct_zero | Fairlearn-EG (LightGBM, DP<=0.10, CF=0) | -0.11326 | 5/0/0 | 0.0000 | +0.09685 | 0.0000 | -0.00658 | 0.3044 |
| direct_zero | LightGBM-CF0 (Drop-S +Cal/t*) | +0.00221 | 1/0/4 | 0.0874 | -0.00137 | 0.3474 | -0.00704 | 0.3262 |
| direct_zero | CatBoost-CF0 (Drop-S +Cal/t*) | +0.00419 | 0/0/5 | 0.0014 | -0.00392 | 0.0070 | -0.01382 | 0.0082 |
| aligned_fair | TabPFN-v2-CF0 (Drop-S +Cal/t*) | +0.00550 | 0/0/5 | 0.0006 | -0.00514 | 0.0020 | -0.00251 | 0.5878 |
| aligned_fair | TabPFN-v2 (+Cal/t*) | +0.00870 | 0/0/5 | 0.0010 | -0.00937 | 0.0020 | -0.07374 | 0.0011 |
| aligned_fair | EBM-CF0 (Glass-Box SOTA, Drop-S +Cal/t*) | +0.00470 | 0/0/5 | 0.0013 | -0.00419 | 0.0011 | -0.00840 | 0.2656 |
| aligned_fair | Fairlearn-EG (LightGBM, DP<=0.10, CF=0) | -0.11267 | 5/0/0 | 0.0000 | +0.09633 | 0.0000 | +0.00394 | 0.4518 |
| aligned_fair | LightGBM-CF0 (Drop-S +Cal/t*) | +0.00279 | 0/0/5 | 0.0215 | -0.00189 | 0.1551 | +0.00348 | 0.5825 |
| aligned_fair | CatBoost-CF0 (Drop-S +Cal/t*) | +0.00478 | 0/0/5 | 0.0003 | -0.00444 | 0.0029 | -0.00330 | 0.4964 |

## 5. Real-Data Disjoint Certification Split (n_cert=3,000) Maurer-Pontil EB Bounds (delta=0.05)

| Comparison Pair | Brier Diff | EB Var(Brier) | EB Radius(Brier) | EB UCB(Brier) | 0-1 Diff | EB Radius(0-1) | EB UCB(0-1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FARD v2 (Aligned-Fair) - FARD v2 (Direct-Zero) | -0.00010 | 0.00010 | 0.00623 | +0.00613 | +0.00200 | 0.01147 | +0.01347 |
| FARD v2 (Direct-Zero) - EBM-CF0 | +0.00057 | 0.00288 | 0.00840 | +0.00897 | -0.00633 | 0.01656 | +0.01023 |
| FARD v2 (Aligned-Fair) - EBM-CF0 | +0.00046 | 0.00281 | 0.00837 | +0.00883 | -0.00433 | 0.01687 | +0.01253 |
