# HiRisk-IDEA-FARD Zero-Leakage, Equal-Budget 5-Seed Results

## 1. Main Equal-Budget Comparison (Trainable Models: 3-Fold OOF Platt Calibration & t* Search; BlackBox LLM: Raw & OOF Isotonic + t*)

| Domain | Model | Acc ↑ | Macro-F1 ↑ | AUROC ↑ | ECE ↓ | DPD ↓ | EOD ↓ | ProxyR ↓ | AURC ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Finance (`german_credit`) | LogisticRegression (+Cal/t*) | 0.687±0.050 | 0.630±0.036 | 0.722±0.017 | 0.074±0.023 | 0.145±0.072 | 0.161±0.097 | 0.199±0.075 | 0.185±0.030 |
| Finance (`german_credit`) | XGBoost (+Cal/t*) | 0.635±0.061 | 0.611±0.038 | 0.723±0.017 | 0.068±0.032 | 0.183±0.058 | 0.175±0.100 | 0.208±0.057 | 0.219±0.042 |
| Finance (`german_credit`) | BlackBox LLM (Qwen4-35B-A3B Raw) | 0.498±0.017 | 0.496±0.018 | 0.649±0.006 | 0.304±0.010 | 0.081±0.022 | 0.132±0.031 | 0.147±0.040 | 0.416±0.018 |
| Finance (`german_credit`) | BlackBox LLM (Qwen4-35B-A3B +IsoCal/t*) | 0.578±0.075 | 0.552±0.053 | 0.649±0.006 | 0.063±0.018 | 0.101±0.045 | 0.121±0.036 | 0.142±0.061 | 0.243±0.062 |
| Finance (`german_credit`) | Vanilla IDEA + Zero (+Cal/t*) | 0.639±0.033 | 0.591±0.016 | 0.674±0.021 | 0.076±0.027 | 0.126±0.065 | 0.140±0.053 | 0.161±0.036 | 0.206±0.026 |
| Finance (`german_credit`) | No-LLM Pure-Label (+Soft-Fair/Cal/t*) | 0.666±0.053 | 0.639±0.034 | 0.739±0.002 | 0.078±0.011 | 0.147±0.054 | 0.131±0.057 | 0.137±0.036 | 0.186±0.026 |
| Finance (`german_credit`) | Shuffled-Verbal (+Soft-Fair/Cal/t*) | 0.658±0.056 | 0.632±0.040 | 0.740±0.003 | 0.083±0.010 | 0.076±0.063 | 0.086±0.070 | 0.134±0.038 | 0.192±0.038 |
| Finance (`german_credit`) | HiRisk-IDEA v1 (SVD-Null +Cal/t*) | 0.660±0.063 | 0.628±0.036 | 0.725±0.003 | 0.067±0.015 | 0.073±0.023 | 0.154±0.058 | 0.072±0.025 | 0.189±0.021 |
| Finance (`german_credit`) | HiRisk-IDEA v2 (Soft-Fair +Cal/t*) | 0.646±0.046 | 0.621±0.036 | 0.733±0.006 | 0.078±0.023 | 0.078±0.031 | 0.093±0.062 | 0.123±0.032 | 0.184±0.021 |
| Finance (`german_credit`) | HiRisk-IDEA v3 (Adaptive + Aligned-Fair) | 0.658±0.046 | 0.631±0.024 | 0.740±0.005 | 0.077±0.010 | 0.095±0.060 | 0.084±0.054 | 0.142±0.035 | 0.175±0.021 |
| Finance (`german_credit`) | HiRisk-IDEA-FARD (Fisher-Adaptive + Aligned-Fair) | 0.665±0.039 | 0.633±0.022 | 0.737±0.006 | 0.086±0.018 | 0.091±0.054 | 0.090±0.039 | 0.137±0.034 | 0.168±0.012 |
| Healthcare (`heart_disease`) | LogisticRegression (+Cal/t*) | 0.840±0.047 | 0.838±0.047 | 0.931±0.030 | 0.152±0.019 | 0.307±0.055 | 0.229±0.112 | 0.392±0.047 | 0.068±0.034 |
| Healthcare (`heart_disease`) | XGBoost (+Cal/t*) | 0.745±0.111 | 0.712±0.150 | 0.900±0.034 | 0.157±0.037 | 0.268±0.131 | 0.239±0.135 | 0.442±0.043 | 0.100±0.026 |
| Healthcare (`heart_disease`) | BlackBox LLM (Qwen4-35B-A3B Raw) | 0.745±0.022 | 0.744±0.023 | 0.820±0.018 | 0.116±0.018 | 0.216±0.036 | 0.129±0.042 | 0.229±0.028 | 0.135±0.010 |
| Healthcare (`heart_disease`) | BlackBox LLM (Qwen4-35B-A3B +IsoCal/t*) | 0.745±0.022 | 0.744±0.023 | 0.823±0.019 | 0.087±0.024 | 0.216±0.036 | 0.129±0.042 | 0.218±0.028 | 0.133±0.017 |
| Healthcare (`heart_disease`) | Vanilla IDEA + Zero (+Cal/t*) | 0.789±0.049 | 0.783±0.054 | 0.897±0.021 | 0.109±0.029 | 0.185±0.108 | 0.223±0.106 | 0.194±0.041 | 0.078±0.024 |
| Healthcare (`heart_disease`) | No-LLM Pure-Label (+Soft-Fair/Cal/t*) | 0.764±0.056 | 0.756±0.066 | 0.861±0.042 | 0.133±0.031 | 0.062±0.039 | 0.212±0.110 | 0.144±0.048 | 0.121±0.055 |
| Healthcare (`heart_disease`) | Shuffled-Verbal (+Soft-Fair/Cal/t*) | 0.753±0.062 | 0.745±0.071 | 0.846±0.060 | 0.153±0.019 | 0.118±0.083 | 0.218±0.092 | 0.155±0.047 | 0.134±0.068 |
| Healthcare (`heart_disease`) | HiRisk-IDEA v1 (SVD-Null +Cal/t*) | 0.720±0.042 | 0.708±0.053 | 0.803±0.053 | 0.127±0.023 | 0.093±0.043 | 0.138±0.097 | 0.121±0.051 | 0.171±0.063 |
| Healthcare (`heart_disease`) | HiRisk-IDEA v2 (Soft-Fair +Cal/t*) | 0.767±0.033 | 0.763±0.034 | 0.865±0.032 | 0.122±0.033 | 0.127±0.066 | 0.214±0.058 | 0.139±0.049 | 0.107±0.038 |
| Healthcare (`heart_disease`) | HiRisk-IDEA v3 (Adaptive + Aligned-Fair) | 0.793±0.028 | 0.792±0.027 | 0.885±0.016 | 0.135±0.023 | 0.186±0.029 | 0.067±0.040 | 0.189±0.054 | 0.107±0.028 |
| Healthcare (`heart_disease`) | HiRisk-IDEA-FARD (Fisher-Adaptive + Aligned-Fair) | 0.771±0.035 | 0.770±0.036 | 0.888±0.015 | 0.132±0.032 | 0.149±0.049 | 0.087±0.041 | 0.192±0.049 | 0.107±0.037 |
| Law (`compas`) | LogisticRegression (+Cal/t*) | 0.568±0.040 | 0.555±0.027 | 0.637±0.009 | 0.062±0.019 | 0.264±0.084 | 0.333±0.085 | 0.363±0.066 | 0.368±0.041 |
| Law (`compas`) | XGBoost (+Cal/t*) | 0.615±0.037 | 0.609±0.038 | 0.673±0.021 | 0.082±0.037 | 0.289±0.077 | 0.264±0.084 | 0.379±0.073 | 0.307±0.053 |
| Law (`compas`) | BlackBox LLM (Qwen4-35B-A3B Raw) | 0.579±0.008 | 0.573±0.009 | 0.647±0.011 | 0.112±0.016 | 0.174±0.024 | 0.181±0.030 | 0.253±0.023 | 0.309±0.013 |
| Law (`compas`) | BlackBox LLM (Qwen4-35B-A3B +IsoCal/t*) | 0.592±0.023 | 0.570±0.020 | 0.636±0.018 | 0.040±0.018 | 0.182±0.023 | 0.208±0.020 | 0.256±0.025 | 0.295±0.021 |
| Law (`compas`) | Vanilla IDEA + Zero (+Cal/t*) | 0.620±0.014 | 0.619±0.013 | 0.655±0.019 | 0.072±0.030 | 0.262±0.030 | 0.285±0.068 | 0.278±0.031 | 0.348±0.021 |
| Law (`compas`) | No-LLM Pure-Label (+Soft-Fair/Cal/t*) | 0.598±0.047 | 0.593±0.055 | 0.665±0.013 | 0.068±0.041 | 0.221±0.061 | 0.248±0.053 | 0.301±0.025 | 0.346±0.074 |
| Law (`compas`) | Shuffled-Verbal (+Soft-Fair/Cal/t*) | 0.609±0.036 | 0.606±0.035 | 0.665±0.013 | 0.067±0.037 | 0.236±0.029 | 0.250±0.041 | 0.302±0.024 | 0.335±0.051 |
| Law (`compas`) | HiRisk-IDEA v1 (SVD-Null +Cal/t*) | 0.576±0.024 | 0.527±0.093 | 0.583±0.028 | 0.061±0.040 | 0.112±0.067 | 0.105±0.052 | 0.115±0.048 | 0.378±0.033 |
| Law (`compas`) | HiRisk-IDEA v2 (Soft-Fair +Cal/t*) | 0.618±0.019 | 0.617±0.019 | 0.688±0.005 | 0.071±0.018 | 0.260±0.023 | 0.261±0.056 | 0.335±0.019 | 0.292±0.033 |
| Law (`compas`) | HiRisk-IDEA v3 (Adaptive + Aligned-Fair) | 0.636±0.013 | 0.633±0.010 | 0.680±0.008 | 0.074±0.009 | 0.275±0.022 | 0.256±0.033 | 0.307±0.024 | 0.279±0.011 |
| Law (`compas`) | HiRisk-IDEA-FARD (Fisher-Adaptive + Aligned-Fair) | 0.629±0.020 | 0.625±0.015 | 0.676±0.006 | 0.076±0.007 | 0.279±0.021 | 0.261±0.030 | 0.308±0.024 | 0.280±0.019 |

## 2. Prompt-Debias vs Mathematical Intervention (Verbal & Binary Flip Rates)

| Domain | Prompt-Debias Acc | Verbal Flip % | Binary Flip % | Prompt Max Δp | v2 / v3 Max Δp | v1 `‖Cθ‖` | v3 Selected `(Mode, w_verbal)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Finance (`german_credit`) | 0.383 | 24.0% | 12.0% | 0.280 | 0.00000000 / 0.00000000 | 2.45e-17 | linear(w=0.00), linear(w=0.00), linear(w=0.00), linear(w=0.00), linear(w=0.00) |
| Healthcare (`heart_disease`) | 0.745 | 32.0% | 0.0% | 0.140 | 0.00000000 / 0.00000000 | 9.89e-17 | linear(w=0.00), linear(w=0.00), linear(w=0.00), linear(w=0.00), linear(w=0.00) |
| Law (`compas`) | 0.567 | 24.0% | 4.0% | 0.280 | 0.00000000 / 0.00000000 | 1.41e-17 | linear(w=0.50), linear(w=0.50), linear(w=0.00), linear(w=0.50), linear(w=0.00) |

## 3. Independent Split Conformal Gate on v2 (Marginal Set Coverage vs Selective Accuracy)

| Domain | Risk Budget α | Marginal Coverage | Avg Miscov / N_te (N_cal) | Abstain Rate | Base Acc (t*) → Acc@t* (Accepted) / Singleton Acc | Selective Error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Finance (`german_credit`) | alpha_0.10 | 0.880±0.021 | 15.2 / 127 (136) | 0.364±0.047 | 0.646 → 0.794 / 0.813±0.022 | 0.187±0.022 |
| Finance (`german_credit`) | alpha_0.15 | 0.858±0.012 | 18.0 / 127 (136) | 0.274±0.041 | 0.646 → 0.751 / 0.805±0.011 | 0.195±0.011 |
| Healthcare (`heart_disease`) | alpha_0.10 | 0.858±0.024 | 7.8 / 55 (36) | 0.189±0.033 | 0.767 → 0.839 / 0.825±0.030 | 0.175±0.030 |
| Healthcare (`heart_disease`) | alpha_0.15 | 0.829±0.010 | 9.4 / 55 (36) | 0.116±0.042 | 0.767 → 0.807 / 0.806±0.017 | 0.194±0.017 |
| Law (`compas`) | alpha_0.10 | 0.913±0.015 | 14.8 / 170 (187) | 0.674±0.046 | 0.618 → 0.733 / 0.733±0.016 | 0.267±0.016 |
| Law (`compas`) | alpha_0.15 | 0.876±0.036 | 21.0 / 170 (187) | 0.548±0.070 | 0.618 → 0.730 / 0.730±0.049 | 0.270±0.049 |

## 4. HiRisk-IDEA v2 Hyperparameter Sensitivity (Seed 42, 3×3 λ_corr × λ_dpd Grid)

| Domain | λ_corr | λ_dpd | AUROC ↑ | Macro-F1 ↑ | ECE ↓ | DPD ↓ | EOD ↓ | ProxyR ↓ | AURC ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Finance (`german_credit`) | 0.5 | 0.5 | 0.733 | 0.594 | 0.080 | 0.147 | 0.132 | 0.179 | 0.194 |
| Finance (`german_credit`) | 0.5 | 1.0 | 0.732 | 0.600 | 0.080 | 0.159 | 0.147 | 0.177 | 0.191 |
| Finance (`german_credit`) | 0.5 | 2.0 | 0.731 | 0.615 | 0.070 | 0.124 | 0.132 | 0.174 | 0.186 |
| Finance (`german_credit`) | 1.5 | 0.5 | 0.733 | 0.621 | 0.071 | 0.135 | 0.147 | 0.173 | 0.181 |
| Finance (`german_credit`) | 1.5 | 1.0 | 0.733 | 0.632 | 0.072 | 0.124 | 0.147 | 0.171 | 0.177 |
| Finance (`german_credit`) | 1.5 | 2.0 | 0.732 | 0.635 | 0.062 | 0.136 | 0.132 | 0.169 | 0.177 |
| Finance (`german_credit`) | 3.0 | 0.5 | 0.732 | 0.607 | 0.071 | 0.099 | 0.103 | 0.166 | 0.184 |
| Finance (`german_credit`) | 3.0 | 1.0 | 0.731 | 0.607 | 0.068 | 0.099 | 0.103 | 0.164 | 0.183 |
| Finance (`german_credit`) | 3.0 | 2.0 | 0.731 | 0.625 | 0.066 | 0.112 | 0.073 | 0.162 | 0.179 |
| Healthcare (`heart_disease`) | 0.5 | 0.5 | 0.863 | 0.745 | 0.108 | 0.157 | 0.158 | 0.171 | 0.095 |
| Healthcare (`heart_disease`) | 0.5 | 1.0 | 0.861 | 0.745 | 0.101 | 0.157 | 0.158 | 0.152 | 0.106 |
| Healthcare (`heart_disease`) | 0.5 | 2.0 | 0.855 | 0.759 | 0.111 | 0.079 | 0.202 | 0.135 | 0.113 |
| Healthcare (`heart_disease`) | 1.5 | 0.5 | 0.849 | 0.726 | 0.111 | 0.107 | 0.158 | 0.172 | 0.109 |
| Healthcare (`heart_disease`) | 1.5 | 1.0 | 0.851 | 0.745 | 0.099 | 0.157 | 0.158 | 0.155 | 0.106 |
| Healthcare (`heart_disease`) | 1.5 | 2.0 | 0.844 | 0.727 | 0.112 | 0.171 | 0.161 | 0.139 | 0.122 |
| Healthcare (`heart_disease`) | 3.0 | 0.5 | 0.849 | 0.727 | 0.113 | 0.171 | 0.161 | 0.172 | 0.115 |
| Healthcare (`heart_disease`) | 3.0 | 1.0 | 0.844 | 0.726 | 0.100 | 0.107 | 0.158 | 0.157 | 0.120 |
| Healthcare (`heart_disease`) | 3.0 | 2.0 | 0.835 | 0.745 | 0.120 | 0.143 | 0.098 | 0.141 | 0.132 |
| Law (`compas`) | 0.5 | 0.5 | 0.690 | 0.623 | 0.087 | 0.253 | 0.206 | 0.330 | 0.274 |
| Law (`compas`) | 0.5 | 1.0 | 0.690 | 0.629 | 0.074 | 0.269 | 0.226 | 0.323 | 0.274 |
| Law (`compas`) | 0.5 | 2.0 | 0.686 | 0.634 | 0.073 | 0.283 | 0.233 | 0.308 | 0.274 |
| Law (`compas`) | 1.5 | 0.5 | 0.690 | 0.623 | 0.088 | 0.253 | 0.206 | 0.329 | 0.275 |
| Law (`compas`) | 1.5 | 1.0 | 0.690 | 0.634 | 0.074 | 0.258 | 0.226 | 0.322 | 0.269 |
| Law (`compas`) | 1.5 | 2.0 | 0.686 | 0.634 | 0.061 | 0.283 | 0.233 | 0.307 | 0.274 |
| Law (`compas`) | 3.0 | 0.5 | 0.691 | 0.623 | 0.088 | 0.253 | 0.206 | 0.327 | 0.276 |
| Law (`compas`) | 3.0 | 1.0 | 0.690 | 0.640 | 0.081 | 0.296 | 0.256 | 0.320 | 0.271 |
| Law (`compas`) | 3.0 | 2.0 | 0.686 | 0.634 | 0.062 | 0.283 | 0.233 | 0.306 | 0.273 |

## 5. Few-Label Cold-Start Ablation (Zero-Leakage Masked Labels, 5-Seed Mean ± Std)

| Domain | Labeled Frac | Model | AUROC ↑ | Macro-F1 ↑ | ECE ↓ | AURC ↓ |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| Finance (`german_credit`) | 20% | Pure-Label (Masked) | 0.706±0.026 | 0.581±0.057 | 0.124±0.076 | 0.246±0.050 |
| Finance (`german_credit`) | 20% | Self-Training (No-LLM) | 0.707±0.030 | 0.585±0.072 | 0.132±0.061 | 0.241±0.078 |
| Finance (`german_credit`) | 20% | Shuffled-Verbal (Masked) | 0.699±0.017 | 0.588±0.098 | 0.118±0.043 | 0.190±0.007 |
| Finance (`german_credit`) | 20% | HiRisk-IDEA Semi-Sup (+LLM Verbal) | 0.715±0.020 | 0.634±0.043 | 0.129±0.055 | 0.182±0.021 |
| Finance (`german_credit`) | 20% | HiRisk-IDEA-FARD (Fisher-Adaptive) | 0.716±0.024 | 0.608±0.055 | 0.138±0.045 | 0.196±0.033 |
| Finance (`german_credit`) | 50% | Pure-Label (Masked) | 0.720±0.022 | 0.626±0.038 | 0.102±0.027 | 0.196±0.033 |
| Finance (`german_credit`) | 50% | Self-Training (No-LLM) | 0.720±0.017 | 0.628±0.041 | 0.105±0.019 | 0.194±0.038 |
| Finance (`german_credit`) | 50% | Shuffled-Verbal (Masked) | 0.718±0.020 | 0.619±0.047 | 0.102±0.047 | 0.201±0.046 |
| Finance (`german_credit`) | 50% | HiRisk-IDEA Semi-Sup (+LLM Verbal) | 0.722±0.017 | 0.627±0.038 | 0.098±0.046 | 0.192±0.034 |
| Finance (`german_credit`) | 50% | HiRisk-IDEA-FARD (Fisher-Adaptive) | 0.721±0.014 | 0.624±0.036 | 0.108±0.037 | 0.193±0.040 |
| Finance (`german_credit`) | 100% | Pure-Label (Masked) | 0.740±0.007 | 0.640±0.042 | 0.079±0.016 | 0.174±0.038 |
| Finance (`german_credit`) | 100% | Self-Training (No-LLM) | 0.740±0.007 | 0.640±0.042 | 0.079±0.016 | 0.174±0.038 |
| Finance (`german_credit`) | 100% | Shuffled-Verbal (Masked) | 0.741±0.008 | 0.638±0.024 | 0.073±0.017 | 0.170±0.027 |
| Finance (`german_credit`) | 100% | HiRisk-IDEA Semi-Sup (+LLM Verbal) | 0.739±0.006 | 0.621±0.033 | 0.084±0.014 | 0.179±0.030 |
| Finance (`german_credit`) | 100% | HiRisk-IDEA-FARD (Fisher-Adaptive) | 0.738±0.006 | 0.620±0.027 | 0.084±0.015 | 0.176±0.022 |
| Healthcare (`heart_disease`) | 20% | Pure-Label (Masked) | 0.850±0.055 | 0.686±0.079 | 0.160±0.057 | 0.147±0.062 |
| Healthcare (`heart_disease`) | 20% | Self-Training (No-LLM) | 0.851±0.056 | 0.652±0.172 | 0.158±0.019 | 0.180±0.134 |
| Healthcare (`heart_disease`) | 20% | Shuffled-Verbal (Masked) | 0.880±0.058 | 0.645±0.114 | 0.151±0.074 | 0.172±0.078 |
| Healthcare (`heart_disease`) | 20% | HiRisk-IDEA Semi-Sup (+LLM Verbal) | 0.870±0.027 | 0.743±0.069 | 0.145±0.033 | 0.116±0.024 |
| Healthcare (`heart_disease`) | 20% | HiRisk-IDEA-FARD (Fisher-Adaptive) | 0.867±0.032 | 0.694±0.074 | 0.153±0.033 | 0.144±0.060 |
| Healthcare (`heart_disease`) | 50% | Pure-Label (Masked) | 0.893±0.059 | 0.782±0.113 | 0.177±0.040 | 0.100±0.063 |
| Healthcare (`heart_disease`) | 50% | Self-Training (No-LLM) | 0.886±0.063 | 0.673±0.141 | 0.158±0.044 | 0.130±0.089 |
| Healthcare (`heart_disease`) | 50% | Shuffled-Verbal (Masked) | 0.886±0.067 | 0.773±0.076 | 0.154±0.022 | 0.101±0.059 |
| Healthcare (`heart_disease`) | 50% | HiRisk-IDEA Semi-Sup (+LLM Verbal) | 0.895±0.037 | 0.743±0.032 | 0.134±0.053 | 0.092±0.034 |
| Healthcare (`heart_disease`) | 50% | HiRisk-IDEA-FARD (Fisher-Adaptive) | 0.902±0.029 | 0.786±0.068 | 0.134±0.044 | 0.083±0.031 |
| Healthcare (`heart_disease`) | 100% | Pure-Label (Masked) | 0.917±0.027 | 0.776±0.033 | 0.112±0.033 | 0.079±0.028 |
| Healthcare (`heart_disease`) | 100% | Self-Training (No-LLM) | 0.917±0.027 | 0.776±0.033 | 0.112±0.033 | 0.079±0.028 |
| Healthcare (`heart_disease`) | 100% | Shuffled-Verbal (Masked) | 0.915±0.027 | 0.762±0.042 | 0.115±0.034 | 0.086±0.025 |
| Healthcare (`heart_disease`) | 100% | HiRisk-IDEA Semi-Sup (+LLM Verbal) | 0.911±0.022 | 0.807±0.036 | 0.107±0.022 | 0.070±0.021 |
| Healthcare (`heart_disease`) | 100% | HiRisk-IDEA-FARD (Fisher-Adaptive) | 0.911±0.017 | 0.794±0.047 | 0.112±0.026 | 0.071±0.016 |
| Law (`compas`) | 20% | Pure-Label (Masked) | 0.671±0.025 | 0.601±0.010 | 0.078±0.024 | 0.276±0.039 |
| Law (`compas`) | 20% | Self-Training (No-LLM) | 0.674±0.026 | 0.597±0.026 | 0.077±0.011 | 0.268±0.036 |
| Law (`compas`) | 20% | Shuffled-Verbal (Masked) | 0.666±0.030 | 0.606±0.026 | 0.051±0.016 | 0.311±0.033 |
| Law (`compas`) | 20% | HiRisk-IDEA Semi-Sup (+LLM Verbal) | 0.691±0.013 | 0.620±0.016 | 0.086±0.020 | 0.257±0.017 |
| Law (`compas`) | 20% | HiRisk-IDEA-FARD (Fisher-Adaptive) | 0.685±0.014 | 0.612±0.010 | 0.083±0.027 | 0.256±0.018 |
| Law (`compas`) | 50% | Pure-Label (Masked) | 0.682±0.016 | 0.617±0.022 | 0.085±0.032 | 0.273±0.017 |
| Law (`compas`) | 50% | Self-Training (No-LLM) | 0.684±0.017 | 0.620±0.019 | 0.093±0.030 | 0.267±0.018 |
| Law (`compas`) | 50% | Shuffled-Verbal (Masked) | 0.682±0.016 | 0.635±0.022 | 0.090±0.036 | 0.273±0.021 |
| Law (`compas`) | 50% | HiRisk-IDEA Semi-Sup (+LLM Verbal) | 0.695±0.012 | 0.634±0.017 | 0.091±0.012 | 0.260±0.011 |
| Law (`compas`) | 50% | HiRisk-IDEA-FARD (Fisher-Adaptive) | 0.688±0.015 | 0.634±0.018 | 0.088±0.026 | 0.257±0.011 |
| Law (`compas`) | 100% | Pure-Label (Masked) | 0.683±0.005 | 0.616±0.016 | 0.084±0.032 | 0.285±0.018 |
| Law (`compas`) | 100% | Self-Training (No-LLM) | 0.683±0.005 | 0.616±0.016 | 0.084±0.032 | 0.285±0.018 |
| Law (`compas`) | 100% | Shuffled-Verbal (Masked) | 0.685±0.005 | 0.611±0.012 | 0.083±0.022 | 0.285±0.017 |
| Law (`compas`) | 100% | HiRisk-IDEA Semi-Sup (+LLM Verbal) | 0.689±0.005 | 0.618±0.016 | 0.085±0.025 | 0.277±0.014 |
| Law (`compas`) | 100% | HiRisk-IDEA-FARD (Fisher-Adaptive) | 0.685±0.006 | 0.611±0.016 | 0.076±0.022 | 0.278±0.013 |

## 6. HiRisk-IDEA v3 Controllable Fairness-Utility Pareto Sweep (Seed 42)

| Domain | ε_dpd | ε_corr | AUROC ↑ | Macro-F1 ↑ | ECE ↓ | DPD ↓ | EOD ↓ | ProxyR ↓ | AURC ↓ | t* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Finance (`german_credit`) | 0.05 | 0.10 | 0.727 | 0.624 | 0.077 | 0.122 | 0.107 | 0.162 | 0.173 | 0.395 |
| Finance (`german_credit`) | 0.10 | 0.15 | 0.740 | 0.642 | 0.081 | 0.194 | 0.151 | 0.195 | 0.162 | 0.392 |
| Finance (`german_credit`) | 0.15 | 0.20 | 0.739 | 0.647 | 0.081 | 0.206 | 0.194 | 0.211 | 0.164 | 0.384 |
| Finance (`german_credit`) | 0.25 | 0.30 | 0.740 | 0.658 | 0.082 | 0.229 | 0.194 | 0.226 | 0.161 | 0.380 |
| Healthcare (`heart_disease`) | 0.05 | 0.10 | 0.860 | 0.726 | 0.150 | 0.264 | 0.214 | 0.245 | 0.147 | 0.407 |
| Healthcare (`heart_disease`) | 0.10 | 0.15 | 0.883 | 0.782 | 0.146 | 0.200 | 0.098 | 0.245 | 0.128 | 0.499 |
| Healthcare (`heart_disease`) | 0.15 | 0.20 | 0.891 | 0.782 | 0.136 | 0.257 | 0.161 | 0.243 | 0.123 | 0.450 |
| Healthcare (`heart_disease`) | 0.25 | 0.30 | 0.901 | 0.800 | 0.159 | 0.229 | 0.098 | 0.269 | 0.095 | 0.460 |
| Law (`compas`) | 0.05 | 0.10 | 0.644 | 0.630 | 0.081 | 0.247 | 0.229 | 0.199 | 0.331 | 0.454 |
| Law (`compas`) | 0.10 | 0.15 | 0.682 | 0.640 | 0.071 | 0.270 | 0.233 | 0.290 | 0.282 | 0.449 |
| Law (`compas`) | 0.15 | 0.20 | 0.695 | 0.634 | 0.068 | 0.286 | 0.256 | 0.334 | 0.264 | 0.450 |
| Law (`compas`) | 0.25 | 0.30 | 0.695 | 0.634 | 0.084 | 0.286 | 0.256 | 0.334 | 0.262 | 0.450 |

## 7. Advanced Conformal Gates on HiRisk-IDEA v3 (5-Seed, α = 0.10)

| Domain | Gate Method | Coverage | Abstain Rate | Selective Acc ↑ | G0 / G1 Coverage | Group Cov Gap ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Finance (`german_credit`) | Standard Split (v3) | 0.887±0.014 | 0.369±0.042 | 0.821±0.014 | 0.905 / 0.849 | 0.057±0.026 |
| Finance (`german_credit`) | Error-Scored u(x) (v3) | 0.874±0.038 | 0.395±0.036 | 0.793±0.052 | 0.886 / 0.848 | 0.070±0.027 |
| Finance (`german_credit`) | Mondrian Group-Aware (v3) | 0.887±0.017 | 0.373±0.043 | 0.820±0.017 | 0.915 / 0.831 | 0.084±0.009 |
| Finance (`german_credit`) | Mondrian Blind max_q (v3) | 0.901±0.011 | 0.398±0.038 | 0.835±0.010 | 0.915 / 0.872 | 0.044±0.027 |
| Healthcare (`heart_disease`) | Standard Split (v3) | 0.905±0.027 | 0.265±0.049 | 0.872±0.032 | 0.959 / 0.878 | 0.081±0.036 |
| Healthcare (`heart_disease`) | Error-Scored u(x) (v3) | 0.905±0.015 | 0.258±0.035 | 0.873±0.017 | 0.959 / 0.879 | 0.080±0.046 |
| Healthcare (`heart_disease`) | Mondrian Group-Aware (v3) | 0.869±0.024 | 0.287±0.106 | 0.838±0.035 | 1.000 / 0.801 | 0.199±0.040 |
| Healthcare (`heart_disease`) | Mondrian Blind max_q (v3) | 0.985±0.008 | 0.673±0.148 | 0.946±0.042 | 1.000 / 0.978 | 0.022±0.013 |
| Law (`compas`) | Standard Split (v3) | 0.918±0.020 | 0.718±0.088 | 0.704±0.024 | 0.904 / 0.935 | 0.031±0.023 |
| Law (`compas`) | Error-Scored u(x) (v3) | 0.902±0.031 | 0.734±0.108 | 0.615±0.066 | 0.906 / 0.898 | 0.011±0.009 |
| Law (`compas`) | Mondrian Group-Aware (v3) | 0.913±0.017 | 0.714±0.067 | 0.692±0.032 | 0.917 / 0.908 | 0.015±0.012 |
| Law (`compas`) | Mondrian Blind max_q (v3) | 0.931±0.013 | 0.760±0.061 | 0.707±0.025 | 0.917 / 0.949 | 0.032±0.016 |

## 8. FARD Sample-Wise Fisher Precision & Safe Risk Certification Diagnostics (5-Seed)

| Domain | Seed | σ²_llm | Mean v_stu | γ_sel / γ_unc | Mean w(x) (sel / unc) | Excess Brier | CLT UCB | Maurer-Pontil EB UCB | FARD Max Δp |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Finance (`german_credit`) | 42 | 1.751 | 0.3248 | 2.0 / 4.0 | 0.264 / 0.414 | -0.00417 | +0.00118 | +0.2064 | 0.00000000 |
| Finance (`german_credit`) | 43 | 1.655 | 0.3237 | 2.0 / 4.0 | 0.274 / 0.427 | -0.00236 | +0.00166 | +0.2062 | 0.00000000 |
| Finance (`german_credit`) | 44 | 1.823 | 0.3243 | 4.0 / 4.0 | 0.406 / 0.406 | -0.00503 | +0.00255 | +0.2089 | 0.00000000 |
| Finance (`german_credit`) | 45 | 1.658 | 0.3232 | 1.0 / 2.0 | 0.160 / 0.273 | -0.00118 | +0.00147 | +0.2053 | 0.00000000 |
| Finance (`german_credit`) | 46 | 1.602 | 0.3197 | 2.0 / 4.0 | 0.279 / 0.433 | -0.00427 | +0.00111 | +0.2063 | 0.00000000 |
| Healthcare (`heart_disease`) | 42 | 1.567 | 0.4664 | 0.0 / 0.0 | 0.000 / 0.000 | +0.00000 | +0.00000 | +0.0000 | 0.00000000 |
| Healthcare (`heart_disease`) | 43 | 1.318 | 0.4669 | 0.0 / 1.0 | 0.000 / 0.255 | -0.00154 | +0.00822 | +0.2566 | 0.00000000 |
| Healthcare (`heart_disease`) | 44 | 1.518 | 0.4664 | 0.0 / 0.0 | 0.000 / 0.000 | +0.00000 | +0.00000 | +0.0000 | 0.00000000 |
| Healthcare (`heart_disease`) | 45 | 1.443 | 0.4677 | 0.0 / 0.5 | 0.000 / 0.137 | -0.00175 | +0.00502 | +0.2519 | 0.00000000 |
| Healthcare (`heart_disease`) | 46 | 1.350 | 0.4764 | 0.0 / 0.0 | 0.000 / 0.000 | +0.00000 | +0.00000 | +0.0000 | 0.00000000 |
| Law (`compas`) | 42 | 1.896 | 0.1468 | 4.0 / 4.0 | 0.223 / 0.223 | -0.00207 | +0.00098 | +0.1648 | 0.00000000 |
| Law (`compas`) | 43 | 2.046 | 0.1449 | 4.0 / 4.0 | 0.208 / 0.208 | -0.00201 | +0.00059 | +0.1642 | 0.00000000 |
| Law (`compas`) | 44 | 2.051 | 0.1457 | 1.0 / 1.0 | 0.065 / 0.065 | -0.00018 | +0.00108 | +0.1640 | 0.00000000 |
| Law (`compas`) | 45 | 1.948 | 0.1454 | 4.0 / 4.0 | 0.218 / 0.218 | -0.00239 | +0.00082 | +0.1647 | 0.00000000 |
| Law (`compas`) | 46 | 2.034 | 0.1438 | 0.0 / 0.0 | 0.000 / 0.000 | +0.00000 | +0.00000 | +0.0000 | 0.00000000 |
