# HiRisk-IDEA-FARD

Official code, cached LLM verbal queries, verification scripts, derived benchmark outputs, and LaTeX manuscript for:

> **HiRisk-IDEA-FARD: Safety-Gated, Fisher-Inspired Distillation and Mathematically Auditable Bias Decomposition for High-Stakes Tabular Decision Support**  
> *Junyi Zhang* (Shandong University)

## Repository Layout

- `hirisk_idea/core/` — Core interpretable EM calibrator (`em_calibrator.py`, including monotonic-constrained `gam_sparse`), counterfactual-invariant algebraic editing & aligned fairness projection (`intervention.py`), Fisher-adaptive risk gating & guarded `ErrProb` ranking (`fard.py`), and conformal selective abstention (`conformal_gate.py`).
- `hirisk_idea/data/` — Benchmark dataset loaders (`german_credit`, `heart_disease`, `compas`, and Folktables `ACSIncome` California 2018 1-Year PUMS). Raw public CSV/PUMS files are excluded from Git via `.gitignore` and are downloaded automatically into `hirisk_idea/cache/datasets/` when scripts run.
- `hirisk_idea/cache/llm_cache.sqlite` — Complete SQLite cache containing all **1,459** `Qwen4-35B-A3B` (`T = 0`) verbal risk queries used across the paper, enabling 100% zero-API offline reproduction of all primary distillation and ablation experiments.
- `hirisk_idea/cache/llm_cache_deepseek.sqlite` — Secondary-teacher SQLite cache containing **370** `DeepSeek-V4.1-Flash` (`T = 0`) training-pool verbal risk queries (`german_credit` 120 + `heart_disease` 100 + `compas` 150) used for the multi-teacher sensitivity audit.
- `hirisk_idea/cache/llm_cache_hy4.sqlite` — Tertiary-teacher SQLite cache containing **370** `Hy4-flash` (`T = 0, reasoning_effort="none"`) training-pool verbal risk queries across the same 370 cases.
- `hirisk_idea/cache/llm_cache_glm.sqlite` — Quaternary-teacher SQLite cache containing **370** `GLM-5.3-Flash` (`T = 0`, native chain-of-thought reasoning with `max_tokens=2048`) training-pool verbal risk queries across the same 370 cases.
- `hirisk_idea/eval/` — Reproducible evaluation, ablation, `TabPFN v2`, `ACSIncome` disjoint-cohort, FARD v3, and multi-teacher sensitivity benchmark scripts (`sota_benchmark_v4_upgrades.py`, `multi_teacher_sensitivity.py`, `sota_benchmark_v3.py`, `sota_benchmark_v2.py`, `fard_ablation_and_stats.py`, etc.).
- `hirisk_idea/outputs/` — Archived Markdown/JSON result summaries (`sota_benchmark_v4.md/.json`, `multi_teacher_sensitivity.md/.json`, `sota_benchmark_v3.md/.json`, `journal_results_summary.md/.json`) and publication figures.
- `manuscript/` — LaTeX source (`main.tex`, `references.bib`, `figures/`) and compiled manuscript PDF (`main.pdf`).

## Environment Setup

```bash
pip install -r hirisk_idea/requirements.txt
```

## Zero-API Reproduction (Using Included LLM Cache)

Run the high-power FARD v3 benchmark (10-seed fixed-pool small-domain stability + 10 completely disjoint Folktables `ACSIncome` cohorts covering 40,000 individuals + $n_{\mathrm{cert}} = 3{,}000$ Empirical-Bernstein evaluation) without making any LLM API calls:

```bash
python -m hirisk_idea.eval.sota_benchmark_v4_upgrades
python -m hirisk_idea.eval.multi_teacher_sensitivity
```

`sota_benchmark_v4_upgrades` verifies `cache_entries == 1459` before and after execution and regenerates `hirisk_idea/outputs/sota_benchmark_v4.md`, `sota_benchmark_v4.json`, and `fig10_fard_v3_upgrades.png`. `multi_teacher_sensitivity` replays all four SQLite caches offline (`1459` `Qwen4-35B-A3B` entries untouched + `370` `DeepSeek-V4.1-Flash` + `370` `Hy4-flash` + `370` `GLM-5.3-Flash`) and regenerates `hirisk_idea/outputs/multi_teacher_sensitivity.md/.json`.

To run the full journal pipeline (`python -m hirisk_idea.run_journal_experiments`) or rebuild cached LLM queries from scratch, provide an OpenAI-compatible API endpoint/key via a local `.env` file (never committed).
