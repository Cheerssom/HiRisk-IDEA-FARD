# Multi-Teacher Sensitivity Audit: Qwen4-35B-A3B vs. DeepSeek-V4.1-Flash vs. No-Teacher

- Primary teacher cache (`E:\Frontiers in Artificial Intelligence\hirisk_idea\cache\llm_cache.sqlite`): **1459** entries (verified untouched).
- Secondary teacher cache (`E:\Frontiers in Artificial Intelligence\hirisk_idea\cache\llm_cache_deepseek.sqlite`): **370** entries (`DeepSeek-V4.1-Flash`, training pools only: 120 + 100 + 150 = 370 cases).
- Exact `sota_benchmark_v4.json` reproduction for Qwen4-35B-A3B: **True**.
- All measured counterfactual sensitivity checks (`cf_max_diff`): **0.0000** across every seed and teacher regime.

## 1. Teacher Pool Quality & Inter-Teacher Agreement (Cached Training Pools)

| Domain | $n_{\mathrm{pool}}$ | Qwen4 AUROC | DeepSeek AUROC | Qwen4 $\hat{\sigma}_{\mathrm{llm}}^2$ (raw / shrunk) | DeepSeek $\hat{\sigma}_{\mathrm{llm}}^2$ (raw / shrunk) | Spearman $r$ | Exact / $\pm 1$-Bin Match | DeepSeek JSON OK / Fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Finance | 120 | 0.756 | 0.723 | 1.538 / 1.533 | 1.669 / 1.645 | 0.841 | 40.0% / 84.2% | 120/120 / 0 |
| Healthcare | 100 | 0.740 | 0.740 | 1.510 / 1.508 | 1.794 / 1.745 | 0.900 | 47.0% / 90.0% | 100/100 / 0 |
| Law | 150 | 0.590 | 0.675 | 1.855 / 1.813 | 1.760 / 1.730 | 0.731 | 44.7% / 92.7% | 150/150 / 0 |

## 2. Downstream FARD v3 10-Seed Comparison (Seeds 42..51, `label_smoothing=0.05`)

| Domain | Branch | Teacher Regime | $\gamma>0$ Rate | Mean $\gamma$ | Acc | Macro-F1 | AUROC | DPD | EOD | $\mathrm{AURC}_{t^*}$ | $\mathrm{AURC}_{\mathrm{ErrProb}}$ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Finance | Unified | No-Teacher | 0.00 | 0.00 | 0.644+-0.057 | 0.618+-0.038 | 0.737+-0.011 | 0.124+-0.050 | 0.102+-0.041 | 0.180+-0.029 | 0.180+-0.029 |
| Finance | Unified | Qwen4-35B-A3B | 0.90 | 2.15 | 0.663+-0.041 | 0.628+-0.025 | 0.735+-0.011 | 0.094+-0.054 | 0.102+-0.052 | 0.168+-0.013 | 0.168+-0.013 |
| Finance | Unified | DeepSeek-V4.1-Flash | 1.00 | 2.45 | 0.655+-0.040 | 0.622+-0.025 | 0.734+-0.011 | 0.103+-0.061 | 0.113+-0.058 | 0.173+-0.017 | 0.173+-0.017 |
| Finance | Direct-Zero | No-Teacher | 0.00 | 0.00 | 0.687+-0.050 | 0.644+-0.032 | 0.736+-0.010 | 0.138+-0.068 | 0.122+-0.065 | 0.167+-0.021 | 0.170+-0.021 |
| Finance | Direct-Zero | Qwen4-35B-A3B | 0.90 | 2.15 | 0.661+-0.048 | 0.627+-0.029 | 0.735+-0.011 | 0.132+-0.064 | 0.127+-0.059 | 0.171+-0.024 | 0.172+-0.024 |
| Finance | Direct-Zero | DeepSeek-V4.1-Flash | 1.00 | 2.45 | 0.661+-0.054 | 0.628+-0.039 | 0.734+-0.010 | 0.147+-0.061 | 0.131+-0.061 | 0.173+-0.024 | 0.173+-0.024 |
| Healthcare | Unified | No-Teacher | 0.00 | 0.00 | 0.811+-0.046 | 0.808+-0.047 | 0.904+-0.032 | 0.173+-0.079 | 0.120+-0.056 | 0.097+-0.036 | 0.097+-0.036 |
| Healthcare | Unified | Qwen4-35B-A3B | 0.00 | 0.00 | 0.811+-0.046 | 0.808+-0.047 | 0.904+-0.032 | 0.173+-0.079 | 0.120+-0.056 | 0.097+-0.036 | 0.097+-0.036 |
| Healthcare | Unified | DeepSeek-V4.1-Flash | 0.00 | 0.00 | 0.811+-0.046 | 0.808+-0.047 | 0.904+-0.032 | 0.173+-0.079 | 0.120+-0.056 | 0.097+-0.036 | 0.097+-0.036 |
| Healthcare | Direct-Zero | No-Teacher | 0.00 | 0.00 | 0.798+-0.058 | 0.788+-0.065 | 0.925+-0.027 | 0.153+-0.074 | 0.162+-0.084 | 0.068+-0.027 | 0.068+-0.027 |
| Healthcare | Direct-Zero | Qwen4-35B-A3B | 0.00 | 0.00 | 0.798+-0.058 | 0.788+-0.065 | 0.925+-0.027 | 0.153+-0.074 | 0.162+-0.084 | 0.068+-0.027 | 0.068+-0.027 |
| Healthcare | Direct-Zero | DeepSeek-V4.1-Flash | 0.00 | 0.00 | 0.798+-0.058 | 0.788+-0.065 | 0.925+-0.027 | 0.153+-0.074 | 0.162+-0.084 | 0.068+-0.027 | 0.068+-0.027 |
| Law | Unified | No-Teacher | 0.00 | 0.00 | 0.631+-0.014 | 0.628+-0.013 | 0.682+-0.016 | 0.253+-0.048 | 0.269+-0.062 | 0.274+-0.026 | 0.274+-0.026 |
| Law | Unified | Qwen4-35B-A3B | 0.90 | 2.90 | 0.629+-0.018 | 0.626+-0.017 | 0.684+-0.017 | 0.250+-0.045 | 0.242+-0.062 | 0.270+-0.025 | 0.270+-0.025 |
| Law | Unified | DeepSeek-V4.1-Flash | 0.80 | 2.50 | 0.630+-0.015 | 0.627+-0.012 | 0.685+-0.017 | 0.245+-0.044 | 0.246+-0.057 | 0.271+-0.025 | 0.271+-0.025 |
| Law | Direct-Zero | No-Teacher | 0.00 | 0.00 | 0.626+-0.020 | 0.624+-0.018 | 0.692+-0.014 | 0.253+-0.051 | 0.285+-0.056 | 0.262+-0.023 | 0.275+-0.047 |
| Law | Direct-Zero | Qwen4-35B-A3B | 0.90 | 2.90 | 0.625+-0.021 | 0.623+-0.018 | 0.695+-0.014 | 0.249+-0.037 | 0.263+-0.056 | 0.255+-0.022 | 0.255+-0.022 |
| Law | Direct-Zero | DeepSeek-V4.1-Flash | 0.80 | 2.50 | 0.631+-0.020 | 0.628+-0.016 | 0.697+-0.013 | 0.255+-0.030 | 0.266+-0.054 | 0.252+-0.020 | 0.263+-0.039 |

## 3. Paired Statistical Tests (10 Seeds; Unadjusted Two-Sided $p$)

| Domain | Comparison | Branch | Metric | Mean A | Mean B | Diff (A-B) | W/T/L | $p_{\mathrm{ttest}}$ | $p_{\mathrm{perm,2s}}$ |
|---|---|---|---|---:|---:|---:|---|---:|---:|
| Finance | DeepSeek vs Qwen4 | Unified | auroc | 0.7340 | 0.7352 | -0.00118 | 5/1/4 | 0.3843 | 0.5977 |
| Finance | DeepSeek vs Qwen4 | Unified | dpd | 0.1027 | 0.0939 | +0.00875 | 3/1/6 | 0.3457 | 0.3984 |
| Finance | DeepSeek vs Qwen4 | Unified | aurc_tstar | 0.1726 | 0.1678 | +0.00475 | 3/0/7 | 0.1842 | 0.1738 |
| Finance | DeepSeek vs Qwen4 | Direct-Zero | auroc | 0.7343 | 0.7346 | -0.00035 | 4/1/5 | 0.6881 | 0.7461 |
| Finance | DeepSeek vs Qwen4 | Direct-Zero | dpd | 0.1473 | 0.1318 | +0.01550 | 2/0/8 | 0.4103 | 0.4141 |
| Finance | DeepSeek vs Qwen4 | Direct-Zero | aurc_tstar | 0.1725 | 0.1706 | +0.00188 | 4/0/6 | 0.6771 | 0.6797 |
| Finance | DeepSeek vs No-Teacher | Unified | auroc | 0.7340 | 0.7370 | -0.00296 | 2/0/8 | 0.0637 | 0.0586 |
| Finance | DeepSeek vs No-Teacher | Unified | dpd | 0.1027 | 0.1241 | -0.02139 | 4/0/6 | 0.3717 | 0.3906 |
| Finance | DeepSeek vs No-Teacher | Unified | aurc_tstar | 0.1726 | 0.1804 | -0.00778 | 5/0/5 | 0.2875 | 0.3750 |
| Finance | DeepSeek vs No-Teacher | Direct-Zero | auroc | 0.7343 | 0.7358 | -0.00157 | 2/0/8 | 0.0530 | 0.0625 |
| Finance | DeepSeek vs No-Teacher | Direct-Zero | dpd | 0.1473 | 0.1379 | +0.00931 | 4/0/6 | 0.5341 | 0.5488 |
| Finance | DeepSeek vs No-Teacher | Direct-Zero | aurc_tstar | 0.1725 | 0.1667 | +0.00586 | 2/0/8 | 0.3994 | 0.4102 |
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
| Healthcare | DeepSeek vs No-Teacher | Unified | auroc | 0.9043 | 0.9043 | +0.00000 | 0/10/0 | 1.0000 | 1.0000 |
| Healthcare | DeepSeek vs No-Teacher | Unified | dpd | 0.1731 | 0.1731 | +0.00000 | 0/10/0 | 1.0000 | 1.0000 |
| Healthcare | DeepSeek vs No-Teacher | Unified | aurc_tstar | 0.0966 | 0.0966 | +0.00000 | 0/10/0 | 1.0000 | 1.0000 |
| Healthcare | DeepSeek vs No-Teacher | Direct-Zero | auroc | 0.9248 | 0.9248 | +0.00000 | 0/10/0 | 1.0000 | 1.0000 |
| Healthcare | DeepSeek vs No-Teacher | Direct-Zero | dpd | 0.1528 | 0.1528 | +0.00000 | 0/10/0 | 1.0000 | 1.0000 |
| Healthcare | DeepSeek vs No-Teacher | Direct-Zero | aurc_tstar | 0.0680 | 0.0680 | +0.00000 | 0/10/0 | 1.0000 | 1.0000 |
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
| Law | DeepSeek vs No-Teacher | Unified | auroc | 0.6853 | 0.6820 | +0.00334 | 5/2/3 | 0.1678 | 0.0938 |
| Law | DeepSeek vs No-Teacher | Unified | dpd | 0.2445 | 0.2528 | -0.00826 | 5/5/0 | 0.0866 | 0.0625 |
| Law | DeepSeek vs No-Teacher | Unified | aurc_tstar | 0.2710 | 0.2735 | -0.00251 | 6/2/2 | 0.2749 | 0.3281 |
| Law | DeepSeek vs No-Teacher | Direct-Zero | auroc | 0.6974 | 0.6917 | +0.00564 | 8/2/0 | 0.0014 | 0.0078 |
| Law | DeepSeek vs No-Teacher | Direct-Zero | dpd | 0.2548 | 0.2527 | +0.00216 | 5/2/3 | 0.8488 | 0.8281 |
| Law | DeepSeek vs No-Teacher | Direct-Zero | aurc_tstar | 0.2522 | 0.2617 | -0.00948 | 8/2/0 | 0.0115 | 0.0078 |
| Law | Qwen4 vs No-Teacher | Unified | auroc | 0.6838 | 0.6820 | +0.00182 | 5/1/4 | 0.3683 | 0.4766 |
| Law | Qwen4 vs No-Teacher | Unified | dpd | 0.2504 | 0.2528 | -0.00242 | 5/3/2 | 0.7809 | 0.7969 |
| Law | Qwen4 vs No-Teacher | Unified | aurc_tstar | 0.2701 | 0.2735 | -0.00338 | 6/1/3 | 0.1288 | 0.1367 |
| Law | Qwen4 vs No-Teacher | Direct-Zero | auroc | 0.6954 | 0.6917 | +0.00370 | 9/1/0 | 0.0003 | 0.0039 |
| Law | Qwen4 vs No-Teacher | Direct-Zero | dpd | 0.2493 | 0.2527 | -0.00338 | 4/3/3 | 0.5627 | 0.6094 |
| Law | Qwen4 vs No-Teacher | Direct-Zero | aurc_tstar | 0.2546 | 0.2617 | -0.00711 | 9/1/0 | 0.0003 | 0.0039 |
