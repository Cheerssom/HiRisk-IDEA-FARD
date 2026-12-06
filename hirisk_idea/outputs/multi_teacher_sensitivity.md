# Multi-Teacher Sensitivity Audit: Four LLM Families vs. No-Teacher

- Primary teacher cache (`E:\Frontiers in Artificial Intelligence\hirisk_idea\cache\llm_cache.sqlite`): **1459** entries (verified untouched).
- Secondary teacher cache (`E:\Frontiers in Artificial Intelligence\hirisk_idea\cache\llm_cache_deepseek.sqlite`): **370** entries (`DeepSeek-V4.1-Flash`, 370 training cases).
- Tertiary teacher cache (`E:\Frontiers in Artificial Intelligence\hirisk_idea\cache\llm_cache_hy4.sqlite`): **370** entries (`Hy4-flash`, 370 training cases).
- Quaternary teacher cache (`E:\Frontiers in Artificial Intelligence\hirisk_idea\cache\llm_cache_glm.sqlite`): **370** entries (`GLM-5.3-Flash`, 370 training cases, native reasoning `max_tokens=2048`).
- Exact `sota_benchmark_v4.json` reproduction for Qwen4-35B-A3B: **True**.
- All measured counterfactual sensitivity checks (`cf_max_diff`): **0.0000** across every seed and teacher regime.

## 1. Teacher Pool Quality & Inter-Teacher Agreement (Cached Training Pools)

| Domain | $n_{\mathrm{pool}}$ | AUROC (Q4 / DS / Hy4 / GLM) | Shrunk $\hat{\sigma}_{\mathrm{llm}}^2$ (Q4 / DS / Hy4 / GLM) | Spearman vs Q4 (DS / Hy4 / GLM) | $\pm 1$-Bin vs Q4 (DS / Hy4 / GLM) | JSON OK / Fallbacks (DS ; Hy4 ; GLM) |
|---|---:|---|---|---|---|---|
| Finance | 120 | 0.756 / 0.723 / 0.708 / 0.742 | 1.533 / 1.645 / 1.708 / 1.427 | 0.841 / 0.797 / 0.752 | 84.2% / 85.8% / 69.2% | 120/120 (0) ; 120/120 (0) ; 119/120 (1) |
| Healthcare | 100 | 0.740 / 0.740 / 0.797 / 0.850 | 1.508 / 1.745 / 1.306 / 1.000 | 0.900 / 0.866 / 0.855 | 90.0% / 87.0% / 84.0% | 100/100 (0) ; 100/100 (0) ; 93/100 (6) |
| Law | 150 | 0.590 / 0.675 / 0.669 / 0.638 | 1.813 / 1.730 / 1.709 / 1.730 | 0.731 / 0.779 / 0.733 | 92.7% / 90.0% / 82.7% | 150/150 (0) ; 150/150 (0) ; 150/150 (0) |

## 2. Downstream FARD v3 10-Seed Comparison (Seeds 42..51, `label_smoothing=0.05`)

| Domain | Branch | Teacher Regime | $\gamma>0$ Rate | Mean $\gamma$ | Acc | Macro-F1 | AUROC | DPD | EOD | $\mathrm{AURC}_{t^*}$ | $\mathrm{AURC}_{\mathrm{ErrProb}}$ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Finance | Unified | No-Teacher | 0.00 | 0.00 | 0.644+-0.057 | 0.618+-0.038 | 0.737+-0.011 | 0.124+-0.050 | 0.102+-0.041 | 0.180+-0.029 | 0.180+-0.029 |
| Finance | Unified | Qwen4-35B-A3B | 0.90 | 2.15 | 0.663+-0.041 | 0.628+-0.025 | 0.735+-0.011 | 0.094+-0.054 | 0.102+-0.052 | 0.168+-0.013 | 0.168+-0.013 |
| Finance | Unified | DeepSeek-V4.1-Flash | 1.00 | 2.45 | 0.655+-0.040 | 0.622+-0.025 | 0.734+-0.011 | 0.103+-0.061 | 0.113+-0.058 | 0.173+-0.017 | 0.173+-0.017 |
| Finance | Unified | Hy4-flash | 1.00 | 2.90 | 0.665+-0.047 | 0.629+-0.027 | 0.736+-0.011 | 0.105+-0.035 | 0.117+-0.052 | 0.169+-0.012 | 0.169+-0.012 |
| Finance | Unified | GLM-5.3-Flash | 0.90 | 2.70 | 0.658+-0.032 | 0.629+-0.017 | 0.739+-0.011 | 0.113+-0.043 | 0.100+-0.060 | 0.167+-0.010 | 0.167+-0.010 |
| Finance | Direct-Zero | No-Teacher | 0.00 | 0.00 | 0.687+-0.050 | 0.644+-0.032 | 0.736+-0.010 | 0.138+-0.068 | 0.122+-0.065 | 0.167+-0.021 | 0.170+-0.021 |
| Finance | Direct-Zero | Qwen4-35B-A3B | 0.90 | 2.15 | 0.661+-0.048 | 0.627+-0.029 | 0.735+-0.011 | 0.132+-0.064 | 0.127+-0.059 | 0.171+-0.024 | 0.172+-0.024 |
| Finance | Direct-Zero | DeepSeek-V4.1-Flash | 1.00 | 2.45 | 0.661+-0.054 | 0.628+-0.039 | 0.734+-0.010 | 0.147+-0.061 | 0.131+-0.061 | 0.173+-0.024 | 0.173+-0.024 |
| Finance | Direct-Zero | Hy4-flash | 1.00 | 2.90 | 0.677+-0.067 | 0.640+-0.042 | 0.734+-0.010 | 0.128+-0.048 | 0.104+-0.064 | 0.171+-0.027 | 0.172+-0.027 |
| Finance | Direct-Zero | GLM-5.3-Flash | 0.90 | 2.70 | 0.667+-0.050 | 0.633+-0.030 | 0.738+-0.010 | 0.140+-0.051 | 0.133+-0.063 | 0.167+-0.025 | 0.167+-0.025 |
| Healthcare | Unified | No-Teacher | 0.00 | 0.00 | 0.811+-0.046 | 0.808+-0.047 | 0.904+-0.032 | 0.173+-0.079 | 0.120+-0.056 | 0.097+-0.036 | 0.097+-0.036 |
| Healthcare | Unified | Qwen4-35B-A3B | 0.00 | 0.00 | 0.811+-0.046 | 0.808+-0.047 | 0.904+-0.032 | 0.173+-0.079 | 0.120+-0.056 | 0.097+-0.036 | 0.097+-0.036 |
| Healthcare | Unified | DeepSeek-V4.1-Flash | 0.00 | 0.00 | 0.811+-0.046 | 0.808+-0.047 | 0.904+-0.032 | 0.173+-0.079 | 0.120+-0.056 | 0.097+-0.036 | 0.097+-0.036 |
| Healthcare | Unified | Hy4-flash | 0.10 | 0.05 | 0.813+-0.046 | 0.810+-0.047 | 0.904+-0.032 | 0.178+-0.083 | 0.127+-0.064 | 0.097+-0.036 | 0.097+-0.036 |
| Healthcare | Unified | GLM-5.3-Flash | 0.20 | 0.10 | 0.813+-0.045 | 0.810+-0.046 | 0.905+-0.031 | 0.168+-0.076 | 0.109+-0.064 | 0.093+-0.037 | 0.093+-0.037 |
| Healthcare | Direct-Zero | No-Teacher | 0.00 | 0.00 | 0.798+-0.058 | 0.788+-0.065 | 0.925+-0.027 | 0.153+-0.074 | 0.162+-0.084 | 0.068+-0.027 | 0.068+-0.027 |
| Healthcare | Direct-Zero | Qwen4-35B-A3B | 0.00 | 0.00 | 0.798+-0.058 | 0.788+-0.065 | 0.925+-0.027 | 0.153+-0.074 | 0.162+-0.084 | 0.068+-0.027 | 0.068+-0.027 |
| Healthcare | Direct-Zero | DeepSeek-V4.1-Flash | 0.00 | 0.00 | 0.798+-0.058 | 0.788+-0.065 | 0.925+-0.027 | 0.153+-0.074 | 0.162+-0.084 | 0.068+-0.027 | 0.068+-0.027 |
| Healthcare | Direct-Zero | Hy4-flash | 0.10 | 0.05 | 0.796+-0.055 | 0.786+-0.062 | 0.924+-0.027 | 0.152+-0.074 | 0.169+-0.082 | 0.068+-0.027 | 0.068+-0.027 |
| Healthcare | Direct-Zero | GLM-5.3-Flash | 0.20 | 0.10 | 0.791+-0.069 | 0.779+-0.077 | 0.925+-0.027 | 0.154+-0.074 | 0.150+-0.091 | 0.070+-0.027 | 0.070+-0.027 |
| Law | Unified | No-Teacher | 0.00 | 0.00 | 0.631+-0.014 | 0.628+-0.013 | 0.682+-0.016 | 0.253+-0.048 | 0.269+-0.062 | 0.274+-0.026 | 0.274+-0.026 |
| Law | Unified | Qwen4-35B-A3B | 0.90 | 2.90 | 0.629+-0.018 | 0.626+-0.017 | 0.684+-0.017 | 0.250+-0.045 | 0.242+-0.062 | 0.270+-0.025 | 0.270+-0.025 |
| Law | Unified | DeepSeek-V4.1-Flash | 0.80 | 2.50 | 0.630+-0.015 | 0.627+-0.012 | 0.685+-0.017 | 0.245+-0.044 | 0.246+-0.057 | 0.271+-0.025 | 0.271+-0.025 |
| Law | Unified | Hy4-flash | 0.90 | 3.20 | 0.631+-0.015 | 0.629+-0.014 | 0.684+-0.018 | 0.254+-0.040 | 0.260+-0.057 | 0.270+-0.023 | 0.270+-0.023 |
| Law | Unified | GLM-5.3-Flash | 0.80 | 2.00 | 0.627+-0.017 | 0.624+-0.014 | 0.686+-0.018 | 0.248+-0.046 | 0.258+-0.071 | 0.268+-0.025 | 0.268+-0.025 |
| Law | Direct-Zero | No-Teacher | 0.00 | 0.00 | 0.626+-0.020 | 0.624+-0.018 | 0.692+-0.014 | 0.253+-0.051 | 0.285+-0.056 | 0.262+-0.023 | 0.275+-0.047 |
| Law | Direct-Zero | Qwen4-35B-A3B | 0.90 | 2.90 | 0.625+-0.021 | 0.623+-0.018 | 0.695+-0.014 | 0.249+-0.037 | 0.263+-0.056 | 0.255+-0.022 | 0.255+-0.022 |
| Law | Direct-Zero | DeepSeek-V4.1-Flash | 0.80 | 2.50 | 0.631+-0.020 | 0.628+-0.016 | 0.697+-0.013 | 0.255+-0.030 | 0.266+-0.054 | 0.252+-0.020 | 0.263+-0.039 |
| Law | Direct-Zero | Hy4-flash | 0.90 | 3.20 | 0.627+-0.022 | 0.625+-0.019 | 0.697+-0.014 | 0.251+-0.038 | 0.260+-0.056 | 0.251+-0.019 | 0.265+-0.053 |
| Law | Direct-Zero | GLM-5.3-Flash | 0.80 | 2.00 | 0.621+-0.021 | 0.619+-0.018 | 0.696+-0.013 | 0.239+-0.026 | 0.262+-0.045 | 0.255+-0.021 | 0.267+-0.041 |

## 3. Paired Statistical Tests (10 Seeds; Unadjusted Two-Sided $p$)

| Domain | Comparison | Branch | Metric | Mean A | Mean B | Diff (A-B) | W/T/L | $p_{\mathrm{ttest}}$ | $p_{\mathrm{perm,2s}}$ |
|---|---|---|---|---:|---:|---:|---|---:|---:|
| Finance | DeepSeek vs Qwen4 | Unified | auroc | 0.7340 | 0.7352 | -0.00118 | 5/1/4 | 0.3843 | 0.5977 |
| Finance | DeepSeek vs Qwen4 | Unified | dpd | 0.1027 | 0.0939 | +0.00875 | 3/1/6 | 0.3457 | 0.3984 |
| Finance | DeepSeek vs Qwen4 | Unified | aurc_tstar | 0.1726 | 0.1678 | +0.00475 | 3/0/7 | 0.1842 | 0.1738 |
| Finance | DeepSeek vs Qwen4 | Direct-Zero | auroc | 0.7343 | 0.7346 | -0.00035 | 4/1/5 | 0.6881 | 0.7461 |
| Finance | DeepSeek vs Qwen4 | Direct-Zero | dpd | 0.1473 | 0.1318 | +0.01550 | 2/0/8 | 0.4103 | 0.4141 |
| Finance | DeepSeek vs Qwen4 | Direct-Zero | aurc_tstar | 0.1725 | 0.1706 | +0.00188 | 4/0/6 | 0.6771 | 0.6797 |
| Finance | Hy4 vs Qwen4 | Unified | auroc | 0.7355 | 0.7352 | +0.00033 | 5/0/5 | 0.5981 | 0.6230 |
| Finance | Hy4 vs Qwen4 | Unified | dpd | 0.1049 | 0.0939 | +0.01094 | 3/1/6 | 0.4820 | 0.5742 |
| Finance | Hy4 vs Qwen4 | Unified | aurc_tstar | 0.1685 | 0.1678 | +0.00069 | 6/0/4 | 0.8785 | 0.9023 |
| Finance | Hy4 vs Qwen4 | Direct-Zero | auroc | 0.7343 | 0.7346 | -0.00035 | 4/1/5 | 0.5217 | 0.5547 |
| Finance | Hy4 vs Qwen4 | Direct-Zero | dpd | 0.1281 | 0.1318 | -0.00367 | 5/1/4 | 0.8305 | 0.8477 |
| Finance | Hy4 vs Qwen4 | Direct-Zero | aurc_tstar | 0.1711 | 0.1706 | +0.00042 | 7/0/3 | 0.9512 | 0.9727 |
| Finance | GLM vs Qwen4 | Unified | auroc | 0.7389 | 0.7352 | +0.00373 | 9/1/0 | 0.0017 | 0.0039 |
| Finance | GLM vs Qwen4 | Unified | dpd | 0.1135 | 0.0939 | +0.01958 | 3/1/6 | 0.1443 | 0.1680 |
| Finance | GLM vs Qwen4 | Unified | aurc_tstar | 0.1671 | 0.1678 | -0.00074 | 6/1/3 | 0.8372 | 0.8438 |
| Finance | GLM vs Qwen4 | Direct-Zero | auroc | 0.7383 | 0.7346 | +0.00364 | 9/1/0 | 0.0023 | 0.0039 |
| Finance | GLM vs Qwen4 | Direct-Zero | dpd | 0.1397 | 0.1318 | +0.00797 | 5/1/4 | 0.6524 | 0.6758 |
| Finance | GLM vs Qwen4 | Direct-Zero | aurc_tstar | 0.1669 | 0.1706 | -0.00371 | 7/1/2 | 0.4773 | 0.4805 |
| Finance | Hy4 vs DeepSeek | Unified | auroc | 0.7355 | 0.7340 | +0.00151 | 5/1/4 | 0.2174 | 0.2188 |
| Finance | Hy4 vs DeepSeek | Unified | dpd | 0.1049 | 0.1027 | +0.00219 | 6/0/4 | 0.8975 | 0.9141 |
| Finance | Hy4 vs DeepSeek | Unified | aurc_tstar | 0.1685 | 0.1726 | -0.00406 | 6/0/4 | 0.4274 | 0.4590 |
| Finance | Hy4 vs DeepSeek | Direct-Zero | auroc | 0.7343 | 0.7343 | +0.00000 | 6/0/4 | 1.0000 | 1.0000 |
| Finance | Hy4 vs DeepSeek | Direct-Zero | dpd | 0.1281 | 0.1473 | -0.01917 | 7/1/2 | 0.0815 | 0.0898 |
| Finance | Hy4 vs DeepSeek | Direct-Zero | aurc_tstar | 0.1711 | 0.1725 | -0.00145 | 8/0/2 | 0.7570 | 0.7246 |
| Finance | GLM vs DeepSeek | Unified | auroc | 0.7389 | 0.7340 | +0.00491 | 9/1/0 | 0.0032 | 0.0039 |
| Finance | GLM vs DeepSeek | Unified | dpd | 0.1135 | 0.1027 | +0.01083 | 5/0/5 | 0.5143 | 0.5195 |
| Finance | GLM vs DeepSeek | Unified | aurc_tstar | 0.1671 | 0.1726 | -0.00549 | 7/0/3 | 0.2367 | 0.2559 |
| Finance | GLM vs DeepSeek | Direct-Zero | auroc | 0.7383 | 0.7343 | +0.00399 | 9/0/1 | 0.0016 | 0.0039 |
| Finance | GLM vs DeepSeek | Direct-Zero | dpd | 0.1397 | 0.1473 | -0.00753 | 6/1/3 | 0.4269 | 0.4336 |
| Finance | GLM vs DeepSeek | Direct-Zero | aurc_tstar | 0.1669 | 0.1725 | -0.00559 | 8/0/2 | 0.1529 | 0.1523 |
| Finance | GLM vs Hy4 | Unified | auroc | 0.7389 | 0.7355 | +0.00340 | 8/1/1 | 0.0028 | 0.0078 |
| Finance | GLM vs Hy4 | Unified | dpd | 0.1135 | 0.1049 | +0.00864 | 5/0/5 | 0.5503 | 0.5996 |
| Finance | GLM vs Hy4 | Unified | aurc_tstar | 0.1671 | 0.1685 | -0.00144 | 7/0/3 | 0.5163 | 0.5020 |
| Finance | GLM vs Hy4 | Direct-Zero | auroc | 0.7383 | 0.7343 | +0.00399 | 10/0/0 | 0.0008 | 0.0020 |
| Finance | GLM vs Hy4 | Direct-Zero | dpd | 0.1397 | 0.1281 | +0.01164 | 2/2/6 | 0.2503 | 0.2344 |
| Finance | GLM vs Hy4 | Direct-Zero | aurc_tstar | 0.1669 | 0.1711 | -0.00414 | 8/0/2 | 0.0693 | 0.0527 |
| Finance | DeepSeek vs No-Teacher | Unified | auroc | 0.7340 | 0.7370 | -0.00296 | 2/0/8 | 0.0637 | 0.0586 |
| Finance | DeepSeek vs No-Teacher | Unified | dpd | 0.1027 | 0.1241 | -0.02139 | 4/0/6 | 0.3717 | 0.3906 |
| Finance | DeepSeek vs No-Teacher | Unified | aurc_tstar | 0.1726 | 0.1804 | -0.00778 | 5/0/5 | 0.2875 | 0.3750 |
| Finance | DeepSeek vs No-Teacher | Direct-Zero | auroc | 0.7343 | 0.7358 | -0.00157 | 2/0/8 | 0.0530 | 0.0625 |
| Finance | DeepSeek vs No-Teacher | Direct-Zero | dpd | 0.1473 | 0.1379 | +0.00931 | 4/0/6 | 0.5341 | 0.5488 |
| Finance | DeepSeek vs No-Teacher | Direct-Zero | aurc_tstar | 0.1725 | 0.1667 | +0.00586 | 2/0/8 | 0.3994 | 0.4102 |
| Finance | Hy4 vs No-Teacher | Unified | auroc | 0.7355 | 0.7370 | -0.00145 | 2/0/8 | 0.1816 | 0.1914 |
| Finance | Hy4 vs No-Teacher | Unified | dpd | 0.1049 | 0.1241 | -0.01920 | 6/0/4 | 0.2952 | 0.3418 |
| Finance | Hy4 vs No-Teacher | Unified | aurc_tstar | 0.1685 | 0.1804 | -0.01184 | 7/0/3 | 0.1373 | 0.0859 |
| Finance | Hy4 vs No-Teacher | Direct-Zero | auroc | 0.7343 | 0.7358 | -0.00157 | 0/1/9 | 0.0029 | 0.0039 |
| Finance | Hy4 vs No-Teacher | Direct-Zero | dpd | 0.1281 | 0.1379 | -0.00987 | 6/2/2 | 0.5146 | 0.5312 |
| Finance | Hy4 vs No-Teacher | Direct-Zero | aurc_tstar | 0.1711 | 0.1667 | +0.00440 | 5/0/5 | 0.5431 | 0.5430 |
| Finance | GLM vs No-Teacher | Unified | auroc | 0.7389 | 0.7370 | +0.00195 | 8/1/1 | 0.0124 | 0.0117 |
| Finance | GLM vs No-Teacher | Unified | dpd | 0.1135 | 0.1241 | -0.01056 | 5/2/3 | 0.3929 | 0.4219 |
| Finance | GLM vs No-Teacher | Unified | aurc_tstar | 0.1671 | 0.1804 | -0.01327 | 7/1/2 | 0.1221 | 0.0234 |
| Finance | GLM vs No-Teacher | Direct-Zero | auroc | 0.7383 | 0.7358 | +0.00242 | 7/2/1 | 0.0233 | 0.0312 |
| Finance | GLM vs No-Teacher | Direct-Zero | dpd | 0.1397 | 0.1379 | +0.00178 | 4/3/3 | 0.8910 | 0.9219 |
| Finance | GLM vs No-Teacher | Direct-Zero | aurc_tstar | 0.1669 | 0.1667 | +0.00027 | 7/1/2 | 0.9698 | 0.9688 |
| Finance | Qwen4 vs No-Teacher | Unified | auroc | 0.7352 | 0.7370 | -0.00177 | 1/1/8 | 0.0472 | 0.0508 |
| Finance | Qwen4 vs No-Teacher | Unified | dpd | 0.0939 | 0.1241 | -0.03014 | 6/1/3 | 0.1511 | 0.1836 |
| Finance | Qwen4 vs No-Teacher | Unified | aurc_tstar | 0.1678 | 0.1804 | -0.01253 | 4/1/5 | 0.2012 | 0.2539 |
| Finance | Qwen4 vs No-Teacher | Direct-Zero | auroc | 0.7346 | 0.7358 | -0.00121 | 1/1/8 | 0.0258 | 0.0312 |
| Finance | Qwen4 vs No-Teacher | Direct-Zero | dpd | 0.1318 | 0.1379 | -0.00619 | 5/1/4 | 0.6495 | 0.6562 |
| Finance | Qwen4 vs No-Teacher | Direct-Zero | aurc_tstar | 0.1706 | 0.1667 | +0.00398 | 3/1/6 | 0.6319 | 0.5938 |
| Healthcare | DeepSeek vs Qwen4 | Unified | auroc | 0.9043 | 0.9043 | +0.00000 | 0/10/0 | 1.0000 | 1.0000 |
| Healthcare | DeepSeek vs Qwen4 | Unified | dpd | 0.1731 | 0.1731 | +0.00000 | 0/10/0 | 1.0000 | 1.0000 |
| Healthcare | DeepSeek vs Qwen4 | Unified | aurc_tstar | 0.0966 | 0.0966 | +0.00000 | 0/10/0 | 1.0000 | 1.0000 |
| Healthcare | DeepSeek vs Qwen4 | Direct-Zero | auroc | 0.9248 | 0.9248 | +0.00000 | 0/10/0 | 1.0000 | 1.0000 |
| Healthcare | DeepSeek vs Qwen4 | Direct-Zero | dpd | 0.1528 | 0.1528 | +0.00000 | 0/10/0 | 1.0000 | 1.0000 |
| Healthcare | DeepSeek vs Qwen4 | Direct-Zero | aurc_tstar | 0.0680 | 0.0680 | +0.00000 | 0/10/0 | 1.0000 | 1.0000 |
| Healthcare | Hy4 vs Qwen4 | Unified | auroc | 0.9037 | 0.9043 | -0.00053 | 0/9/1 | 0.3434 | 1.0000 |
| Healthcare | Hy4 vs Qwen4 | Unified | dpd | 0.1783 | 0.1731 | +0.00526 | 0/9/1 | 0.3434 | 1.0000 |
| Healthcare | Hy4 vs Qwen4 | Unified | aurc_tstar | 0.0974 | 0.0966 | +0.00088 | 0/9/1 | 0.3434 | 1.0000 |
| Healthcare | Hy4 vs Qwen4 | Direct-Zero | auroc | 0.9241 | 0.9248 | -0.00067 | 0/9/1 | 0.3434 | 1.0000 |
| Healthcare | Hy4 vs Qwen4 | Direct-Zero | dpd | 0.1525 | 0.1528 | -0.00029 | 1/9/0 | 0.3434 | 1.0000 |
| Healthcare | Hy4 vs Qwen4 | Direct-Zero | aurc_tstar | 0.0682 | 0.0680 | +0.00012 | 0/9/1 | 0.3434 | 1.0000 |
| Healthcare | GLM vs Qwen4 | Unified | auroc | 0.9048 | 0.9043 | +0.00053 | 1/8/1 | 0.8966 | 1.0000 |
| Healthcare | GLM vs Qwen4 | Unified | dpd | 0.1681 | 0.1731 | -0.00500 | 1/8/1 | 0.6167 | 1.0000 |
| Healthcare | GLM vs Qwen4 | Unified | aurc_tstar | 0.0928 | 0.0966 | -0.00380 | 1/8/1 | 0.5231 | 1.0000 |
| Healthcare | GLM vs Qwen4 | Direct-Zero | auroc | 0.9247 | 0.9248 | -0.00013 | 0/9/1 | 0.3434 | 1.0000 |
| Healthcare | GLM vs Qwen4 | Direct-Zero | dpd | 0.1542 | 0.1528 | +0.00143 | 0/9/1 | 0.3434 | 1.0000 |
| Healthcare | GLM vs Qwen4 | Direct-Zero | aurc_tstar | 0.0698 | 0.0680 | +0.00180 | 1/8/1 | 0.4816 | 1.0000 |
| Healthcare | Hy4 vs DeepSeek | Unified | auroc | 0.9037 | 0.9043 | -0.00053 | 0/9/1 | 0.3434 | 1.0000 |
| Healthcare | Hy4 vs DeepSeek | Unified | dpd | 0.1783 | 0.1731 | +0.00526 | 0/9/1 | 0.3434 | 1.0000 |
| Healthcare | Hy4 vs DeepSeek | Unified | aurc_tstar | 0.0974 | 0.0966 | +0.00088 | 0/9/1 | 0.3434 | 1.0000 |
| Healthcare | Hy4 vs DeepSeek | Direct-Zero | auroc | 0.9241 | 0.9248 | -0.00067 | 0/9/1 | 0.3434 | 1.0000 |
| Healthcare | Hy4 vs DeepSeek | Direct-Zero | dpd | 0.1525 | 0.1528 | -0.00029 | 1/9/0 | 0.3434 | 1.0000 |
| Healthcare | Hy4 vs DeepSeek | Direct-Zero | aurc_tstar | 0.0682 | 0.0680 | +0.00012 | 0/9/1 | 0.3434 | 1.0000 |
| Healthcare | GLM vs DeepSeek | Unified | auroc | 0.9048 | 0.9043 | +0.00053 | 1/8/1 | 0.8966 | 1.0000 |
| Healthcare | GLM vs DeepSeek | Unified | dpd | 0.1681 | 0.1731 | -0.00500 | 1/8/1 | 0.6167 | 1.0000 |
| Healthcare | GLM vs DeepSeek | Unified | aurc_tstar | 0.0928 | 0.0966 | -0.00380 | 1/8/1 | 0.5231 | 1.0000 |
| Healthcare | GLM vs DeepSeek | Direct-Zero | auroc | 0.9247 | 0.9248 | -0.00013 | 0/9/1 | 0.3434 | 1.0000 |
| Healthcare | GLM vs DeepSeek | Direct-Zero | dpd | 0.1542 | 0.1528 | +0.00143 | 0/9/1 | 0.3434 | 1.0000 |
| Healthcare | GLM vs DeepSeek | Direct-Zero | aurc_tstar | 0.0698 | 0.0680 | +0.00180 | 1/8/1 | 0.4816 | 1.0000 |
| Healthcare | GLM vs Hy4 | Unified | auroc | 0.9048 | 0.9037 | +0.00107 | 2/7/1 | 0.7967 | 0.7500 |
| Healthcare | GLM vs Hy4 | Unified | dpd | 0.1681 | 0.1783 | -0.01026 | 2/7/1 | 0.3633 | 0.5000 |
| Healthcare | GLM vs Hy4 | Unified | aurc_tstar | 0.0928 | 0.0974 | -0.00468 | 2/7/1 | 0.4350 | 0.7500 |
| Healthcare | GLM vs Hy4 | Direct-Zero | auroc | 0.9247 | 0.9241 | +0.00053 | 1/8/1 | 0.4620 | 1.0000 |
| Healthcare | GLM vs Hy4 | Direct-Zero | dpd | 0.1542 | 0.1525 | +0.00172 | 0/8/2 | 0.2583 | 0.5000 |
| Healthcare | GLM vs Hy4 | Direct-Zero | aurc_tstar | 0.0698 | 0.0682 | +0.00168 | 2/7/1 | 0.5122 | 1.0000 |
| Healthcare | DeepSeek vs No-Teacher | Unified | auroc | 0.9043 | 0.9043 | +0.00000 | 0/10/0 | 1.0000 | 1.0000 |
| Healthcare | DeepSeek vs No-Teacher | Unified | dpd | 0.1731 | 0.1731 | +0.00000 | 0/10/0 | 1.0000 | 1.0000 |
| Healthcare | DeepSeek vs No-Teacher | Unified | aurc_tstar | 0.0966 | 0.0966 | +0.00000 | 0/10/0 | 1.0000 | 1.0000 |
| Healthcare | DeepSeek vs No-Teacher | Direct-Zero | auroc | 0.9248 | 0.9248 | +0.00000 | 0/10/0 | 1.0000 | 1.0000 |
| Healthcare | DeepSeek vs No-Teacher | Direct-Zero | dpd | 0.1528 | 0.1528 | +0.00000 | 0/10/0 | 1.0000 | 1.0000 |
| Healthcare | DeepSeek vs No-Teacher | Direct-Zero | aurc_tstar | 0.0680 | 0.0680 | +0.00000 | 0/10/0 | 1.0000 | 1.0000 |
| Healthcare | Hy4 vs No-Teacher | Unified | auroc | 0.9037 | 0.9043 | -0.00053 | 0/9/1 | 0.3434 | 1.0000 |
| Healthcare | Hy4 vs No-Teacher | Unified | dpd | 0.1783 | 0.1731 | +0.00526 | 0/9/1 | 0.3434 | 1.0000 |
| Healthcare | Hy4 vs No-Teacher | Unified | aurc_tstar | 0.0974 | 0.0966 | +0.00088 | 0/9/1 | 0.3434 | 1.0000 |
| Healthcare | Hy4 vs No-Teacher | Direct-Zero | auroc | 0.9241 | 0.9248 | -0.00067 | 0/9/1 | 0.3434 | 1.0000 |
| Healthcare | Hy4 vs No-Teacher | Direct-Zero | dpd | 0.1525 | 0.1528 | -0.00029 | 1/9/0 | 0.3434 | 1.0000 |
| Healthcare | Hy4 vs No-Teacher | Direct-Zero | aurc_tstar | 0.0682 | 0.0680 | +0.00012 | 0/9/1 | 0.3434 | 1.0000 |
| Healthcare | GLM vs No-Teacher | Unified | auroc | 0.9048 | 0.9043 | +0.00053 | 1/8/1 | 0.8966 | 1.0000 |
| Healthcare | GLM vs No-Teacher | Unified | dpd | 0.1681 | 0.1731 | -0.00500 | 1/8/1 | 0.6167 | 1.0000 |
| Healthcare | GLM vs No-Teacher | Unified | aurc_tstar | 0.0928 | 0.0966 | -0.00380 | 1/8/1 | 0.5231 | 1.0000 |
| Healthcare | GLM vs No-Teacher | Direct-Zero | auroc | 0.9247 | 0.9248 | -0.00013 | 0/9/1 | 0.3434 | 1.0000 |
| Healthcare | GLM vs No-Teacher | Direct-Zero | dpd | 0.1542 | 0.1528 | +0.00143 | 0/9/1 | 0.3434 | 1.0000 |
| Healthcare | GLM vs No-Teacher | Direct-Zero | aurc_tstar | 0.0698 | 0.0680 | +0.00180 | 1/8/1 | 0.4816 | 1.0000 |
| Healthcare | Qwen4 vs No-Teacher | Unified | auroc | 0.9043 | 0.9043 | +0.00000 | 0/10/0 | 1.0000 | 1.0000 |
| Healthcare | Qwen4 vs No-Teacher | Unified | dpd | 0.1731 | 0.1731 | +0.00000 | 0/10/0 | 1.0000 | 1.0000 |
| Healthcare | Qwen4 vs No-Teacher | Unified | aurc_tstar | 0.0966 | 0.0966 | +0.00000 | 0/10/0 | 1.0000 | 1.0000 |
| Healthcare | Qwen4 vs No-Teacher | Direct-Zero | auroc | 0.9248 | 0.9248 | +0.00000 | 0/10/0 | 1.0000 | 1.0000 |
| Healthcare | Qwen4 vs No-Teacher | Direct-Zero | dpd | 0.1528 | 0.1528 | +0.00000 | 0/10/0 | 1.0000 | 1.0000 |
| Healthcare | Qwen4 vs No-Teacher | Direct-Zero | aurc_tstar | 0.0680 | 0.0680 | +0.00000 | 0/10/0 | 1.0000 | 1.0000 |
| Law | DeepSeek vs Qwen4 | Unified | auroc | 0.6853 | 0.6838 | +0.00152 | 7/1/2 | 0.1367 | 0.1328 |
| Law | DeepSeek vs Qwen4 | Unified | dpd | 0.2445 | 0.2504 | -0.00584 | 3/4/3 | 0.4100 | 0.5625 |
| Law | DeepSeek vs Qwen4 | Unified | aurc_tstar | 0.2710 | 0.2701 | +0.00087 | 4/1/5 | 0.5774 | 0.6250 |
| Law | DeepSeek vs Qwen4 | Direct-Zero | auroc | 0.6974 | 0.6954 | +0.00194 | 6/1/3 | 0.0327 | 0.0430 |
| Law | DeepSeek vs Qwen4 | Direct-Zero | dpd | 0.2548 | 0.2493 | +0.00554 | 2/4/4 | 0.5796 | 0.5625 |
| Law | DeepSeek vs Qwen4 | Direct-Zero | aurc_tstar | 0.2522 | 0.2546 | -0.00238 | 5/1/4 | 0.2523 | 0.2656 |
| Law | Hy4 vs Qwen4 | Unified | auroc | 0.6845 | 0.6838 | +0.00071 | 7/1/2 | 0.4170 | 0.4102 |
| Law | Hy4 vs Qwen4 | Unified | dpd | 0.2541 | 0.2504 | +0.00371 | 2/4/4 | 0.3617 | 0.4062 |
| Law | Hy4 vs Qwen4 | Unified | aurc_tstar | 0.2700 | 0.2701 | -0.00018 | 6/1/3 | 0.8297 | 0.8281 |
| Law | Hy4 vs Qwen4 | Direct-Zero | auroc | 0.6972 | 0.6954 | +0.00173 | 9/1/0 | 0.0030 | 0.0039 |
| Law | Hy4 vs Qwen4 | Direct-Zero | dpd | 0.2514 | 0.2493 | +0.00206 | 3/5/2 | 0.7659 | 0.8125 |
| Law | Hy4 vs Qwen4 | Direct-Zero | aurc_tstar | 0.2510 | 0.2546 | -0.00356 | 7/1/2 | 0.0228 | 0.0156 |
| Law | GLM vs Qwen4 | Unified | auroc | 0.6859 | 0.6838 | +0.00207 | 4/2/4 | 0.3452 | 0.4453 |
| Law | GLM vs Qwen4 | Unified | dpd | 0.2477 | 0.2504 | -0.00262 | 4/2/4 | 0.7594 | 0.8047 |
| Law | GLM vs Qwen4 | Unified | aurc_tstar | 0.2677 | 0.2701 | -0.00245 | 4/1/5 | 0.6291 | 0.9492 |
| Law | GLM vs Qwen4 | Direct-Zero | auroc | 0.6963 | 0.6954 | +0.00082 | 4/3/3 | 0.1690 | 0.2344 |
| Law | GLM vs Qwen4 | Direct-Zero | dpd | 0.2393 | 0.2493 | -0.01002 | 5/3/2 | 0.1992 | 0.1250 |
| Law | GLM vs Qwen4 | Direct-Zero | aurc_tstar | 0.2554 | 0.2546 | +0.00078 | 4/1/5 | 0.4772 | 0.5039 |
| Law | Hy4 vs DeepSeek | Unified | auroc | 0.6845 | 0.6853 | -0.00081 | 4/2/4 | 0.3948 | 0.4141 |
| Law | Hy4 vs DeepSeek | Unified | dpd | 0.2541 | 0.2445 | +0.00955 | 1/5/4 | 0.1416 | 0.1875 |
| Law | Hy4 vs DeepSeek | Unified | aurc_tstar | 0.2700 | 0.2710 | -0.00105 | 5/1/4 | 0.5053 | 0.6367 |
| Law | Hy4 vs DeepSeek | Direct-Zero | auroc | 0.6972 | 0.6974 | -0.00021 | 4/1/5 | 0.8108 | 0.8320 |
| Law | Hy4 vs DeepSeek | Direct-Zero | dpd | 0.2514 | 0.2548 | -0.00349 | 4/3/3 | 0.7707 | 0.7812 |
| Law | Hy4 vs DeepSeek | Direct-Zero | aurc_tstar | 0.2510 | 0.2522 | -0.00119 | 5/1/4 | 0.5978 | 0.6133 |
| Law | GLM vs DeepSeek | Unified | auroc | 0.6859 | 0.6853 | +0.00055 | 2/4/4 | 0.8134 | 0.9375 |
| Law | GLM vs DeepSeek | Unified | dpd | 0.2477 | 0.2445 | +0.00322 | 2/5/3 | 0.4595 | 0.5000 |
| Law | GLM vs DeepSeek | Unified | aurc_tstar | 0.2677 | 0.2710 | -0.00332 | 4/2/4 | 0.4793 | 0.8984 |
| Law | GLM vs DeepSeek | Direct-Zero | auroc | 0.6963 | 0.6974 | -0.00112 | 1/2/7 | 0.0550 | 0.0391 |
| Law | GLM vs DeepSeek | Direct-Zero | dpd | 0.2393 | 0.2548 | -0.01556 | 7/3/0 | 0.0430 | 0.0156 |
| Law | GLM vs DeepSeek | Direct-Zero | aurc_tstar | 0.2554 | 0.2522 | +0.00315 | 2/2/6 | 0.0681 | 0.0547 |
| Law | GLM vs Hy4 | Unified | auroc | 0.6859 | 0.6845 | +0.00136 | 2/2/6 | 0.6124 | 0.9609 |
| Law | GLM vs Hy4 | Unified | dpd | 0.2477 | 0.2541 | -0.00633 | 5/3/2 | 0.3802 | 0.4219 |
| Law | GLM vs Hy4 | Unified | aurc_tstar | 0.2677 | 0.2700 | -0.00227 | 4/1/5 | 0.6365 | 0.8789 |
| Law | GLM vs Hy4 | Direct-Zero | auroc | 0.6963 | 0.6972 | -0.00091 | 2/1/7 | 0.2244 | 0.2344 |
| Law | GLM vs Hy4 | Direct-Zero | dpd | 0.2393 | 0.2514 | -0.01208 | 4/3/3 | 0.2049 | 0.2188 |
| Law | GLM vs Hy4 | Direct-Zero | aurc_tstar | 0.2554 | 0.2510 | +0.00434 | 2/1/7 | 0.0232 | 0.0156 |
| Law | DeepSeek vs No-Teacher | Unified | auroc | 0.6853 | 0.6820 | +0.00334 | 5/2/3 | 0.1678 | 0.0938 |
| Law | DeepSeek vs No-Teacher | Unified | dpd | 0.2445 | 0.2528 | -0.00826 | 5/5/0 | 0.0866 | 0.0625 |
| Law | DeepSeek vs No-Teacher | Unified | aurc_tstar | 0.2710 | 0.2735 | -0.00251 | 6/2/2 | 0.2749 | 0.3281 |
| Law | DeepSeek vs No-Teacher | Direct-Zero | auroc | 0.6974 | 0.6917 | +0.00564 | 8/2/0 | 0.0014 | 0.0078 |
| Law | DeepSeek vs No-Teacher | Direct-Zero | dpd | 0.2548 | 0.2527 | +0.00216 | 5/2/3 | 0.8488 | 0.8281 |
| Law | DeepSeek vs No-Teacher | Direct-Zero | aurc_tstar | 0.2522 | 0.2617 | -0.00948 | 8/2/0 | 0.0115 | 0.0078 |
| Law | Hy4 vs No-Teacher | Unified | auroc | 0.6845 | 0.6820 | +0.00253 | 7/1/2 | 0.2504 | 0.2656 |
| Law | Hy4 vs No-Teacher | Unified | dpd | 0.2541 | 0.2528 | +0.00129 | 3/3/4 | 0.8715 | 0.8750 |
| Law | Hy4 vs No-Teacher | Unified | aurc_tstar | 0.2700 | 0.2735 | -0.00356 | 5/1/4 | 0.1370 | 0.1680 |
| Law | Hy4 vs No-Teacher | Direct-Zero | auroc | 0.6972 | 0.6917 | +0.00543 | 9/1/0 | 0.0000 | 0.0039 |
| Law | Hy4 vs No-Teacher | Direct-Zero | dpd | 0.2514 | 0.2527 | -0.00133 | 5/2/3 | 0.9017 | 0.8906 |
| Law | Hy4 vs No-Teacher | Direct-Zero | aurc_tstar | 0.2510 | 0.2617 | -0.01067 | 9/1/0 | 0.0005 | 0.0039 |
| Law | GLM vs No-Teacher | Unified | auroc | 0.6859 | 0.6820 | +0.00389 | 4/2/4 | 0.1573 | 0.2109 |
| Law | GLM vs No-Teacher | Unified | dpd | 0.2477 | 0.2528 | -0.00504 | 4/5/1 | 0.1078 | 0.1250 |
| Law | GLM vs No-Teacher | Unified | aurc_tstar | 0.2677 | 0.2735 | -0.00582 | 5/2/3 | 0.1621 | 0.1250 |
| Law | GLM vs No-Teacher | Direct-Zero | auroc | 0.6963 | 0.6917 | +0.00452 | 8/2/0 | 0.0011 | 0.0078 |
| Law | GLM vs No-Teacher | Direct-Zero | dpd | 0.2393 | 0.2527 | -0.01340 | 5/3/2 | 0.2174 | 0.2656 |
| Law | GLM vs No-Teacher | Direct-Zero | aurc_tstar | 0.2554 | 0.2617 | -0.00633 | 7/2/1 | 0.0094 | 0.0156 |
| Law | Qwen4 vs No-Teacher | Unified | auroc | 0.6838 | 0.6820 | +0.00182 | 5/1/4 | 0.3683 | 0.4766 |
| Law | Qwen4 vs No-Teacher | Unified | dpd | 0.2504 | 0.2528 | -0.00242 | 5/3/2 | 0.7809 | 0.7969 |
| Law | Qwen4 vs No-Teacher | Unified | aurc_tstar | 0.2701 | 0.2735 | -0.00338 | 6/1/3 | 0.1288 | 0.1367 |
| Law | Qwen4 vs No-Teacher | Direct-Zero | auroc | 0.6954 | 0.6917 | +0.00370 | 9/1/0 | 0.0003 | 0.0039 |
| Law | Qwen4 vs No-Teacher | Direct-Zero | dpd | 0.2493 | 0.2527 | -0.00338 | 4/3/3 | 0.5627 | 0.6094 |
| Law | Qwen4 vs No-Teacher | Direct-Zero | aurc_tstar | 0.2546 | 0.2617 | -0.00711 | 9/1/0 | 0.0003 | 0.0039 |
