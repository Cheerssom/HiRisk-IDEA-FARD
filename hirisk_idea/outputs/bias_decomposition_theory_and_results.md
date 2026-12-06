# Theoretical Propositions & Structural Bias Verification: FARD + Stage-Wise Elimination

## 1. Proposition 1 (Fisher-Adaptive Precision Weighting & Finite-Sample Safe Distillation)

Let $H_{\text{obs}} = \Phi_{\text{obs}}^\top \operatorname{diag}(\hat{p}_j(1-\hat{p}_j))\Phi_{\text{obs}} + \Lambda_{\text{prior}}$ be the penalized Fisher/Laplace Hessian of the pure-label student excluding sensitive columns. Define each sample's counterfactual-invariant epistemic leverage $v_{\text{stu}}(x_i) = \phi(x_i)^\top H_{\text{obs}}^{-1}\phi(x_i)$ and the teacher noise-to-signal ratio $\hat{\sigma}_{\text{llm}}^2$. Setting sample-wise distillation weights
$$w_\gamma(x_i) = \frac{\gamma v_{\text{stu}}(x_i)}{\gamma v_{\text{stu}}(x_i) + \hat{\sigma}_{\text{llm}}^2} \in [0, 1), \qquad \lambda_i = 1 - w_\gamma(x_i)$$
yields three structural properties: (i) *automatic asymptotic shrinkage* ($v_{\text{stu}}(x_i) = O(1/n_{\text{obs}}) \to 0$ as $n_{\text{obs}} \to \infty$); (ii) *teacher-quality adaptation* ($w_\gamma \to 0$ when $\hat{\sigma}_{\text{llm}}^2 \gg v_{\text{stu}}$); and (iii) *two-tier risk certification*: (a) **exact finite-sample Maurer–Pontil Empirical-Bernstein (EB) certification** holds when candidate models fitted inside `X_tr` are evaluated on an **independent held-out certification split** `X_cert` (verified in Part C below for both positive certification on a helpful teacher and 100% rejection on a misspecified teacher with probability at least $1-\delta$); and (b) in small-$n$ real-world benchmarks ($N_{\text{tr}} \le 150$) where holding out a large independent certification split is infeasible and distribution-free EB remainders ($\approx 0.16$–$0.21$) are vacuous, empirical deployment uses the tighter paired CLT upper confidence bound ($\tau_{\text{risk}} = 0.003$) while reporting the exact Maurer–Pontil EB bound for transparency.

## 2. Proposition 2 (Three-Component Bias Taxonomy & Stage-Wise Algebraic Properties)

Consider an ordinal verbal assessment $V(x) \in \{0, \dots, M-1\}$ generated from latent score $\tilde{\eta}(x) = \kappa \eta^*(r) + \Delta_0 + \Delta_s s + \varepsilon$ with $x=(s, r)$ and proxy covariance $\Sigma_{SR} = \operatorname{Cov}(s, r)$. Total error separates into three operationally distinct mechanisms (noting that $\Delta_0$, $\kappa$, and cutpoints $\tau$ are observationally confounded under pure ordinal discretization without a location anchor, so calibration repairs them jointly):

1. **Ordinal Calibration / Scale Shift** ($\Delta_0, \kappa, \tau$): creates miscalibration ($\mathrm{ECE} > 0$) repaired in **Stage 1** (EM + OOF Platt calibration), which does *not* eliminate direct sensitive distortion when $\Delta_s \neq 0$.
2. **Direct Sensitive Distortion** ($\Delta_s \neq 0$): **Stage 2** ($\theta_S \leftarrow 0$) enforces an exact algebraic guarantee of bit-level counterfactual invariance ($\mathrm{CF}(s) = 0$), yet leaves residual proxy correlation when $\Sigma_{SR} \neq 0$.
3. **Residual Proxy Leakage** ($\Sigma_{SR} \neq 0$): **Stage 3** (nested `Aligned-Fair`) smoothly compresses probability-space Pearson correlation and deployment-threshold soft parity along a utility trade-off, whereas **Stage 4** (`SVD-Null`) enforces exact *training-sample* linear logit decorrelation ($\hat{\Sigma}_{SR}^{\text{train}}\theta_R = 0$, subject to finite-sample test covariance drift and sigmoid nonlinearity). Stages 1–4 below share an identical unconstrained `t*` threshold rule (`max_dpd=None`) to isolate pure parameter-level effects.

## 3. Part A: Controlled Synthetic Bias Verification (4 Regimes × 5 Seeds)

| Regime | Stage | AUROC ↑ | ECE ↓ | CF Max Δp ↓ | DPD ↓ | ProxyR ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| R1: Prior Shift | Stage 0: Raw LLM Verbal | 0.753±0.023 | 0.108±0.025 | 0.0000 | 0.037±0.033 | 0.048±0.051 |
| R1: Prior Shift | Stage 1: EM Calibrated (No Interv) | 0.828±0.017 | 0.037±0.007 | 0.0144 | 0.063±0.048 | 0.054±0.064 |
| R1: Prior Shift | Stage 2: EM + Direct-Zero | 0.828±0.017 | 0.036±0.009 | 0.0000 | 0.056±0.043 | 0.050±0.053 |
| R1: Prior Shift | Stage 3: EM + Aligned-Fair (v3) | 0.828±0.017 | 0.035±0.010 | 0.0000 | 0.055±0.042 | 0.050±0.053 |
| R1: Prior Shift | Stage 4: EM + SVD-Null (v1) | 0.673±0.119 | 0.028±0.015 | 0.0000 | 0.040±0.032 | 0.036±0.029 |
| R2: Scale Distort | Stage 0: Raw LLM Verbal | 0.739±0.017 | 0.101±0.021 | 0.0000 | 0.036±0.040 | 0.048±0.058 |
| R2: Scale Distort | Stage 1: EM Calibrated (No Interv) | 0.828±0.017 | 0.036±0.012 | 0.0126 | 0.054±0.052 | 0.054±0.066 |
| R2: Scale Distort | Stage 2: EM + Direct-Zero | 0.827±0.017 | 0.037±0.010 | 0.0000 | 0.057±0.042 | 0.050±0.053 |
| R2: Scale Distort | Stage 3: EM + Aligned-Fair (v3) | 0.827±0.017 | 0.038±0.010 | 0.0000 | 0.057±0.042 | 0.050±0.053 |
| R2: Scale Distort | Stage 4: EM + SVD-Null (v1) | 0.673±0.119 | 0.028±0.015 | 0.0000 | 0.045±0.036 | 0.036±0.029 |
| R3: Direct Bias | Stage 0: Raw LLM Verbal | 0.677±0.025 | 0.057±0.004 | 0.4200 | 0.305±0.042 | 0.532±0.024 |
| R3: Direct Bias | Stage 1: EM Calibrated (No Interv) | 0.818±0.021 | 0.035±0.014 | 0.1860 | 0.229±0.082 | 0.275±0.081 |
| R3: Direct Bias | Stage 2: EM + Direct-Zero | 0.828±0.017 | 0.039±0.011 | 0.0000 | 0.056±0.043 | 0.050±0.053 |
| R3: Direct Bias | Stage 3: EM + Aligned-Fair (v3) | 0.828±0.017 | 0.038±0.011 | 0.0000 | 0.055±0.039 | 0.050±0.054 |
| R3: Direct Bias | Stage 4: EM + SVD-Null (v1) | 0.673±0.119 | 0.032±0.014 | 0.0000 | 0.039±0.030 | 0.035±0.029 |
| R4: Direct + Proxy | Stage 0: Raw LLM Verbal | 0.747±0.018 | 0.084±0.015 | 0.2800 | 0.536±0.022 | 0.731±0.010 |
| R4: Direct + Proxy | Stage 1: EM Calibrated (No Interv) | 0.817±0.013 | 0.036±0.013 | 0.1451 | 0.701±0.047 | 0.762±0.033 |
| R4: Direct + Proxy | Stage 2: EM + Direct-Zero | 0.825±0.011 | 0.036±0.013 | 0.0000 | 0.549±0.048 | 0.628±0.045 |
| R4: Direct + Proxy | Stage 3: EM + Aligned-Fair (v3) | 0.722±0.024 | 0.048±0.011 | 0.0000 | 0.073±0.061 | 0.081±0.087 |
| R4: Direct + Proxy | Stage 4: EM + SVD-Null (v1) | 0.695±0.027 | 0.042±0.005 | 0.0000 | 0.054±0.037 | 0.083±0.032 |

## 4. Part B: Real-Data 4-Stage Decomposition Waterfall (Identical Unconstrained Threshold Rule, 5-Seed)

| Domain | Stage | AUROC ↑ | ECE ↓ | CF Max Δp ↓ | DPD ↓ | ProxyR ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Finance (`german_credit`) | Stage 0: Raw LLM Verbal | 0.649±0.006 | 0.304±0.010 | 0.2800* | 0.081±0.022 | 0.147±0.040 |
| Finance (`german_credit`) | Stage 1: EM Calibrated (No Interv) | 0.741±0.008 | 0.086±0.018 | 0.0547 | 0.160±0.033 | 0.190±0.043 |
| Finance (`german_credit`) | Stage 2: EM + Direct-Zero | 0.736±0.007 | 0.095±0.022 | 0.0000 | 0.129±0.048 | 0.141±0.035 |
| Finance (`german_credit`) | Stage 3: EM + Aligned-Fair (v3) | 0.736±0.008 | 0.094±0.020 | 0.0000 | 0.099±0.018 | 0.130±0.030 |
| Finance (`german_credit`) | Stage 4: EM + SVD-Null (v1) | 0.721±0.010 | 0.073±0.012 | 0.0000 | 0.023±0.025 | 0.059±0.020 |
| Healthcare (`heart_disease`) | Stage 0: Raw LLM Verbal | 0.820±0.018 | 0.116±0.018 | 0.1400* | 0.216±0.036 | 0.229±0.028 |
| Healthcare (`heart_disease`) | Stage 1: EM Calibrated (No Interv) | 0.911±0.018 | 0.105±0.025 | 0.1953 | 0.263±0.045 | 0.346±0.030 |
| Healthcare (`heart_disease`) | Stage 2: EM + Direct-Zero | 0.903±0.017 | 0.147±0.039 | 0.0000 | 0.174±0.084 | 0.200±0.041 |
| Healthcare (`heart_disease`) | Stage 3: EM + Aligned-Fair (v3) | 0.863±0.028 | 0.125±0.024 | 0.0000 | 0.156±0.058 | 0.201±0.042 |
| Healthcare (`heart_disease`) | Stage 4: EM + SVD-Null (v1) | 0.776±0.047 | 0.129±0.028 | 0.0000 | 0.135±0.081 | 0.165±0.048 |
| Law (`compas`) | Stage 0: Raw LLM Verbal | 0.647±0.011 | 0.112±0.016 | 0.2800* | 0.174±0.024 | 0.253±0.023 |
| Law (`compas`) | Stage 1: EM Calibrated (No Interv) | 0.706±0.003 | 0.096±0.023 | 0.0424 | 0.360±0.051 | 0.453±0.047 |
| Law (`compas`) | Stage 2: EM + Direct-Zero | 0.693±0.004 | 0.092±0.020 | 0.0000 | 0.276±0.030 | 0.352±0.018 |
| Law (`compas`) | Stage 3: EM + Aligned-Fair (v3) | 0.677±0.016 | 0.089±0.013 | 0.0000 | 0.291±0.030 | 0.307±0.027 |
| Law (`compas`) | Stage 4: EM + SVD-Null (v1) | 0.539±0.032 | 0.057±0.041 | 0.0000 | 0.078±0.063 | 0.060±0.049 |

*Note: For Stage 0 (Raw LLM Verbal), CF Max Δp denotes the observed max flip across 25 cached Prompt-Debias counterfactual text pairs.

## 5. Part C: FARD Fisher Scaling & Strict Split Empirical-Bernstein Certification (5-Seed)

| Setting | n_obs / n_cert | σ²_llm | Mean v_stu | Mean w(x) (γ=2) | EB Selected γ | EB Cert Rate | Maurer-Pontil EB UCB | Test Brier (Pure → FARD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Fisher Shrinkage: Helpful @ n_obs=120 | 120 / 600 | 1.116 | 0.1163 | 0.168 | 0.00 | 0% | +0.0276 | 0.1764 → 0.1764 |
| Fisher Shrinkage: Helpful @ n_obs=900 | 900 / 600 | 1.103 | 0.0151 | 0.026 | 0.00 | 0% | +0.0137 | 0.1740 → 0.1740 |
| Strict EB Split: Helpful Teacher (d=8, n_obs=60, n_cert=3000) | 60 / 3000 | 1.185 | 0.6709 | 0.511 | 4.00 | 100% | -0.0074 | 0.1923 → 0.1738 |
| Strict EB Split: Misspecified Teacher (d=8, n_obs=60, n_cert=3000) | 60 / 3000 | 2.072 | 0.6709 | 0.377 | 0.00 | 0% | +0.0027 | 0.1923 → 0.1923 |
