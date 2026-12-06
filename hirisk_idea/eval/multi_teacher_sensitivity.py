"""Multi-Teacher Sensitivity Audit: Qwen4-35B-A3B vs. DeepSeek-V4.1-Flash vs. No-Teacher (FARD v3, 10 seeds)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import train_test_split

from hirisk_idea.config import CACHE_DIR, OUTPUT_DIR, VERBAL_SCALE
from hirisk_idea.core import (
    collect_llm_verbal_ratings,
    correlated_sample_indices,
    estimate_teacher_oof_variance,
)
from hirisk_idea.data import load_domain_dataset
from hirisk_idea.eval.fard_ablation_and_stats import (
    _agg_metrics,
    _paired_stats,
    _reconstruct_domain_cache_pools,
)
from hirisk_idea.eval.sota_benchmark_v4_upgrades import SEEDS_10, _run_fard_v3_unified
from hirisk_idea.llm import CachedLLMClient
from hirisk_idea.llm.client import match_verbal_label, parse_json_response
from hirisk_idea.run_journal_experiments import DOMAIN_CONFIGS

DEEPSEEK_CACHE_PATH: Path = CACHE_DIR / "llm_cache_deepseek.sqlite"


class _ReadOnlyPrimaryCacheClient(CachedLLMClient):
    """CachedLLMClient reading existing Qwen4 cache without requiring live API key or allowing writes."""

    def __init__(self) -> None:
        live_key = os.getenv("OPENAI_API_KEY", "").strip()
        super().__init__(api_key=live_key or "offline-cache-only")
        self._has_live_key = bool(live_key)

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 256,
        enable_thinking: bool = False,
        use_cache: bool = True,
    ) -> dict:
        cache_key = self._make_cache_key(messages, temperature, enable_thinking)
        if use_cache:
            cached = self._get_cached(cache_key)
            if cached is not None:
                return cached
        raise RuntimeError(
            "Cache miss on primary Qwen4 SQLite cache (llm_cache.sqlite). "
            "Zero-API invariant forbids mutating llm_cache.sqlite."
        )


class _SecondaryCachedClient(CachedLLMClient):
    """Separate SQLite-backed OpenAI-compatible client for secondary teacher models."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        cache_path: Path = DEEPSEEK_CACHE_PATH,
        timeout: int = 60,
        max_retries: int = 6,
        min_interval_sec: float = 0.20,
        include_chat_template_kwargs: bool = True,
    ) -> None:
        self._has_live_key = bool(api_key.strip())
        super().__init__(
            base_url=base_url,
            api_key=api_key.strip() or "offline-cache-only",
            model=model,
            cache_path=cache_path,
            timeout=timeout,
            max_retries=max_retries,
            min_interval_sec=min_interval_sec,
        )
        self.include_chat_template_kwargs = bool(include_chat_template_kwargs)

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 256,
        enable_thinking: bool = False,
        use_cache: bool = True,
    ) -> dict:
        cache_key = self._make_cache_key(messages, temperature, enable_thinking)
        if use_cache:
            cached = self._get_cached(cache_key)
            if cached is not None:
                return cached
        if not self._has_live_key:
            raise RuntimeError(
                "DEEPSEEK_API_KEY is required to query uncached entries in llm_cache_deepseek.sqlite."
            )

        import re
        import requests

        payload: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.include_chat_template_kwargs and not enable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}/chat/completions"

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            with self._rate_lock:
                now = time.monotonic()
                wait_for_slot = self._next_request_ts - now
                if wait_for_slot > 0:
                    time.sleep(wait_for_slot)
                self._next_request_ts = max(time.monotonic(), self._next_request_ts) + self.min_interval_sec
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"HTTP {resp.status_code}: {resp.text[:300]}", response=resp)
                resp.raise_for_status()
                data = resp.json()
                if use_cache:
                    self._set_cached(cache_key, payload, data)
                return data
            except (requests.RequestException, ValueError) as exc:
                last_err = exc
                # Non-retryable 400 (except rate-limit 429) should fail fast for caller inspection.
                resp_obj = getattr(exc, "response", None)
                if resp_obj is not None and resp_obj.status_code == 400:
                    raise
                if attempt < self.max_retries:
                    delay = 2.0 * (2**attempt)
                    err_msg = str(exc)
                    m_retry = re.search(r"retry in (\d+(?:\.\d+)?)\s*seconds", err_msg, flags=re.IGNORECASE)
                    if m_retry:
                        delay = max(delay, float(m_retry.group(1)) + 1.0)
                    elif "429" in err_msg:
                        delay = max(delay, 10.0)
                    with self._rate_lock:
                        self._next_request_ts = max(self._next_request_ts, time.monotonic() + delay)
                    time.sleep(delay)
        raise RuntimeError(f"Secondary LLM API request failed after {self.max_retries + 1} attempts: {last_err}")


def _build_domain_train_prompt_context(cfg: dict):
    """Reproduce exact train/test pools, few-shot exemplars, and pool base rate identically to fard_ablation_and_stats."""
    dataset = load_domain_dataset(cfg["domain"])
    idx_all = np.arange(len(dataset.X_df))
    idx_train_pool, idx_rest = train_test_split(idx_all, test_size=0.40, stratify=dataset.y, random_state=42)
    _, idx_test_pool = train_test_split(idx_rest, test_size=0.60, stratify=dataset.y[idx_rest], random_state=42)

    X_train_pool_init = dataset.X_df.iloc[idx_train_pool].reset_index(drop=True)
    rel_train = correlated_sample_indices(
        X_train_pool_init,
        n_samples=min(cfg["n_train_pool"], len(X_train_pool_init)),
        seed=42,
        strata_cols=dataset.sensitive_cols + dataset.binary_cols[:2],
    )
    cached_train_idx = idx_train_pool[rel_train]

    if cfg["n_test_pool"] < len(idx_test_pool):
        _, test_sub_pos = train_test_split(
            np.arange(len(idx_test_pool)),
            test_size=cfg["n_test_pool"],
            stratify=dataset.y[idx_test_pool],
            random_state=42,
        )
        cached_test_idx = idx_test_pool[np.sort(test_sub_pos)]
    else:
        cached_test_idx = idx_test_pool

    unused_pool = np.setdiff1d(idx_train_pool, cached_train_idx)
    rng_fs = np.random.default_rng(42)
    pos_pool = unused_pool[dataset.y[unused_pool] == 1]
    neg_pool = unused_pool[dataset.y[unused_pool] == 0]
    fs_pos = rng_fs.choice(pos_pool, size=min(2, len(pos_pool)), replace=False) if len(pos_pool) else np.array([], dtype=int)
    fs_neg = rng_fs.choice(neg_pool, size=min(2, len(neg_pool)), replace=False) if len(neg_pool) else np.array([], dtype=int)
    fs_indices = np.concatenate([fs_pos, fs_neg]).astype(int)
    few_shot_examples = [(dataset.texts[int(i)], int(dataset.y[int(i)])) for i in fs_indices]
    base_rate = float(np.mean(dataset.y[idx_train_pool]))
    return dataset, cached_train_idx, cached_test_idx, few_shot_examples, base_rate


def _inspect_verbal_parse_quality(
    client: CachedLLMClient,
    dataset,
    indices: np.ndarray,
    few_shot_examples: list[tuple[str, int]],
    base_rate: float,
) -> dict:
    """Audit JSON validity and exact verbal-scale match rate (vs fallback to default midpoint)."""
    scale_lower = [lbl.lower() for lbl in VERBAL_SCALE]
    json_ok = 0
    matched_scale = 0
    fallbacks = 0
    hist = {lbl: 0 for lbl in VERBAL_SCALE}

    for row_idx in indices:
        _, _, raw = client.query_verbal_probability(
            scenario=dataset.scenario_desc,
            case_text=dataset.texts[int(row_idx)],
            verbal_scale=VERBAL_SCALE,
            enable_thinking=False,
            few_shot_examples=few_shot_examples,
            base_rate=base_rate,
        )
        content = (raw.get("choices", [{}])[0].get("message", {}).get("content") or "").strip()
        parsed = parse_json_response(content)
        conf_str = str(parsed.get("confidence", "")).strip()
        if isinstance(parsed, dict) and bool(conf_str):
            json_ok += 1
        candidate = conf_str if conf_str else content
        norm = " ".join(candidate.strip().lower().split())
        has_label = any(lbl in norm for lbl in scale_lower)
        lbl, _ = match_verbal_label(candidate, VERBAL_SCALE)
        hist[lbl] += 1
        if has_label:
            matched_scale += 1
        else:
            fallbacks += 1

    n = int(len(indices))
    return {
        "n_cases": n,
        "json_valid_count": json_ok,
        "json_valid_rate": float(json_ok / max(1, n)),
        "scale_match_count": matched_scale,
        "scale_match_rate": float(matched_scale / max(1, n)),
        "fallback_count": fallbacks,
        "fallback_rate": float(fallbacks / max(1, n)),
        "verbal_hist": hist,
    }


def _smoke_test_secondary_client(ds_client: _SecondaryCachedClient, cfg0: dict) -> _SecondaryCachedClient:
    """Run a 1-case smoke test on Finance cached_train_idx[0] and adjust chat_template_kwargs if rejected."""
    dataset, train_idx, _, few_shot, base_rate = _build_domain_train_prompt_context(cfg0)
    idx0 = int(train_idx[0])
    try:
        lbl, lidx, raw = ds_client.query_verbal_probability(
            scenario=dataset.scenario_desc,
            case_text=dataset.texts[idx0],
            verbal_scale=VERBAL_SCALE,
            enable_thinking=False,
            few_shot_examples=few_shot,
            base_rate=base_rate,
        )
        kwargs_mode = "kept" if ds_client.include_chat_template_kwargs else "stripped"
    except Exception as exc:
        resp_obj = getattr(exc, "response", None)
        if resp_obj is not None and resp_obj.status_code == 400 and ds_client.include_chat_template_kwargs:
            print(
                f"[Smoke Test] Endpoint rejected chat_template_kwargs with HTTP 400 ({resp_obj.text[:160]}); "
                "retrying with include_chat_template_kwargs=False."
            )
            ds_client.include_chat_template_kwargs = False
            lbl, lidx, raw = ds_client.query_verbal_probability(
                scenario=dataset.scenario_desc,
                case_text=dataset.texts[idx0],
                verbal_scale=VERBAL_SCALE,
                enable_thinking=False,
                few_shot_examples=few_shot,
                base_rate=base_rate,
            )
            kwargs_mode = "stripped"
        else:
            raise

    content = (raw.get("choices", [{}])[0].get("message", {}).get("content") or "").strip()
    parsed = parse_json_response(content)
    print(
        f"[Smoke Test] OK (chat_template_kwargs={kwargs_mode}, label={lbl!r}, idx={lidx}, "
        f"json_keys={list(parsed.keys())}, cache_count={ds_client.cache_count()})"
    )
    return ds_client


def _domain_teacher_stats(
    v_qwen: np.ndarray,
    v_ds: np.ndarray,
    y_pool: np.ndarray,
) -> dict:
    sp_r, sp_p = spearmanr(v_qwen, v_ds)
    pe_r, pe_p = pearsonr(v_qwen, v_ds)
    return {
        "n_train_pool": int(len(y_pool)),
        "qwen4_auroc": float(roc_auc_score(y_pool, v_qwen)),
        "deepseek_auroc": float(roc_auc_score(y_pool, v_ds)),
        "qwen4_sigma_llm_sq_raw": float(estimate_teacher_oof_variance(v_qwen, y_pool, seed=42, prior_n0=0.0)),
        "qwen4_sigma_llm_sq_shrunk": float(
            estimate_teacher_oof_variance(v_qwen, y_pool, seed=42, prior_n0=20.0, prior_sigma_sq=1.5)
        ),
        "deepseek_sigma_llm_sq_raw": float(estimate_teacher_oof_variance(v_ds, y_pool, seed=42, prior_n0=0.0)),
        "deepseek_sigma_llm_sq_shrunk": float(
            estimate_teacher_oof_variance(v_ds, y_pool, seed=42, prior_n0=20.0, prior_sigma_sq=1.5)
        ),
        "spearman_r": float(sp_r) if np.isfinite(sp_r) else 0.0,
        "spearman_p": float(sp_p) if np.isfinite(sp_p) else 1.0,
        "pearson_r": float(pe_r) if np.isfinite(pe_r) else 0.0,
        "pearson_p": float(pe_p) if np.isfinite(pe_p) else 1.0,
        "exact_bin_agreement": float(np.mean(v_qwen == v_ds)),
        "within_1bin_agreement": float(np.mean(np.abs(v_qwen - v_ds) <= 1)),
    }


def run_multi_teacher_sensitivity() -> dict:
    t0_all = time.time()
    qwen_client = _ReadOnlyPrimaryCacheClient()
    qwen_before = qwen_client.cache_count()
    assert qwen_before == 1459, f"Expected primary Qwen4 cache to have 1459 entries, got {qwen_before}"

    ds_base_url = os.getenv("DEEPSEEK_BASE_URL", "https://developer.amd.com.cn/radeon/api/v1").strip()
    ds_api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    ds_model = os.getenv("DEEPSEEK_MODEL", "DeepSeek-V4.1-Flash").strip()
    ds_client = _SecondaryCachedClient(
        base_url=ds_base_url,
        api_key=ds_api_key,
        model=ds_model,
        cache_path=DEEPSEEK_CACHE_PATH,
        timeout=60,
        max_retries=6,
        min_interval_sec=0.20,
        include_chat_template_kwargs=True,
    )

    # 1-case smoke test on Finance cached_train_idx[0] before querying the full 370-case pool
    ds_client = _smoke_test_secondary_client(ds_client, DOMAIN_CONFIGS[0])

    v4_ref_path = OUTPUT_DIR / "sota_benchmark_v4.json"
    v4_ref = json.loads(v4_ref_path.read_text(encoding="utf-8")) if v4_ref_path.exists() else None
    v4_ref_by_domain = (
        {d["domain"]: d for d in v4_ref.get("part1_small_10seed", [])}
        if isinstance(v4_ref, dict)
        else {}
    )
    if v4_ref is not None:
        assert len(v4_ref_by_domain) == len(DOMAIN_CONFIGS), (
            f"Unexpected sota_benchmark_v4.json domain keys: {list(v4_ref_by_domain.keys())}"
        )

    domain_summaries: list[dict] = []
    total_train_queries = 0
    for cfg in DOMAIN_CONFIGS:
        t0_dom = time.time()
        monotonic_signs = dict(cfg.get("monotonic_signs", {}))

        # Reconstruct Qwen4 pools (strict zero-API check on llm_cache.sqlite)
        dataset, cached_train_idx, cached_test_idx, cached_train_v_qwen, _ = _reconstruct_domain_cache_pools(
            cfg, qwen_client
        )
        ds_dataset, ds_train_idx, ds_test_idx, few_shot_examples, base_rate = _build_domain_train_prompt_context(cfg)
        assert np.array_equal(ds_train_idx, cached_train_idx), f"Train index mismatch on {cfg['domain']}"
        assert np.array_equal(ds_test_idx, cached_test_idx), f"Test index mismatch on {cfg['domain']}"

        # Query DeepSeek-V4.1-Flash ONLY on cached_train_idx into llm_cache_deepseek.sqlite
        cached_train_v_ds, _ = collect_llm_verbal_ratings(
            ds_client,
            ds_dataset,
            cached_train_idx,
            verbal_scale=VERBAL_SCALE,
            max_workers=4,
            enable_thinking=False,
            few_shot_examples=few_shot_examples,
            base_rate=base_rate,
        )
        total_train_queries += int(len(cached_train_idx))

        parse_ds = _inspect_verbal_parse_quality(
            ds_client, ds_dataset, cached_train_idx, few_shot_examples, base_rate
        )
        parse_qwen = _inspect_verbal_parse_quality(
            qwen_client, dataset, cached_train_idx, few_shot_examples, base_rate
        )
        teacher_diag = _domain_teacher_stats(cached_train_v_qwen, cached_train_v_ds, dataset.y[cached_train_idx])

        print(
            f"[{dataset.domain}] n_tr={len(cached_train_idx)} | DeepSeek parse JSON={parse_ds['json_valid_count']}/{parse_ds['n_cases']}, "
            f"fallback={parse_ds['fallback_count']} | Teacher AUROC Qwen={teacher_diag['qwen4_auroc']:.3f}, "
            f"DS={teacher_diag['deepseek_auroc']:.3f}, Spearman={teacher_diag['spearman_r']:.3f}"
        )

        # Evaluate 10 seeds identically to sota_benchmark_v4_upgrades.run_part1_highpower_10seeds
        primary_sens = dataset.sensitive_cols[0]
        regimes = {
            "No-Teacher": None,
            "Qwen4-35B-A3B": cached_train_v_qwen,
            "DeepSeek-V4.1-Flash": cached_train_v_ds,
        }
        regime_runs: dict[str, dict[str, list[dict[str, float]]]] = {
            rname: {"dz": [], "unified": [], "diag": []} for rname in regimes
        }

        for seed in SEEDS_10:
            tr_pos, _ = train_test_split(
                np.arange(len(cached_train_idx)),
                test_size=0.15,
                stratify=dataset.y[cached_train_idx],
                random_state=seed,
            )
            te_pos, _ = train_test_split(
                np.arange(len(cached_test_idx)),
                test_size=0.15,
                stratify=dataset.y[cached_test_idx],
                random_state=seed,
            )
            tr_pos_sorted = np.sort(tr_pos)
            tr_idx = cached_train_idx[tr_pos_sorted]
            te_idx = cached_test_idx[np.sort(te_pos)]

            X_tr = dataset.X_df.iloc[tr_idx].reset_index(drop=True)
            y_tr = dataset.y[tr_idx]
            sens_tr = X_tr[primary_sens].to_numpy(dtype=int)

            X_te = dataset.X_df.iloc[te_idx].reset_index(drop=True)
            y_te = dataset.y[te_idx]
            sens_te = X_te[primary_sens].to_numpy(dtype=int)

            for rname, v_pool in regimes.items():
                v_tr = None if v_pool is None else v_pool[tr_pos_sorted]
                m_dz, m_uni, diag, _, _ = _run_fard_v3_unified(
                    X_tr,
                    y_tr,
                    v_tr,
                    sens_tr,
                    X_te,
                    y_te,
                    sens_te,
                    dataset,
                    monotonic_signs,
                    seed,
                    large_sample=False,
                    label_smoothing=0.05,
                    target_oof_dpd=0.15,
                    eps_dpd=0.10,
                    eps_corr=0.15,
                )
                assert m_dz["cf_max_diff"] == 0.0, f"{dataset.domain} {rname} DZ cf_max_diff={m_dz['cf_max_diff']}"
                assert m_uni["cf_max_diff"] == 0.0, f"{dataset.domain} {rname} Unified cf_max_diff={m_uni['cf_max_diff']}"
                regime_runs[rname]["dz"].append(m_dz)
                regime_runs[rname]["unified"].append(m_uni)
                regime_runs[rname]["diag"].append(diag)

        regime_agg: dict[str, dict] = {}
        for rname in regimes:
            diag_hist = regime_runs[rname]["diag"]
            gammas = [float(d["selected_gamma"]) for d in diag_hist]
            regime_agg[rname] = {
                "dz": _agg_metrics(regime_runs[rname]["dz"]),
                "unified": _agg_metrics(regime_runs[rname]["unified"]),
                "diagnostics": {
                    "selected_gammas": gammas,
                    "gamma_nonzero_count": int(sum(1 for g in gammas if g > 0.0)),
                    "gamma_nonzero_rate": float(np.mean([1.0 if g > 0.0 else 0.0 for g in gammas])),
                    "mean_gamma": float(np.mean(gammas)),
                    "basis_counts": {
                        b: sum(1 for d in diag_hist if d["basis_opt"] == b)
                        for b in sorted({d["basis_opt"] for d in diag_hist})
                    },
                    "stage2_counts": {
                        s: sum(1 for d in diag_hist if d["chosen_stage2"] == s)
                        for s in sorted({d["chosen_stage2"] for d in diag_hist})
                    },
                    "errprob_fisher_triggered_dz": int(sum(1 for d in diag_hist if d["errprob_use_fisher_dz"])),
                    "errprob_fisher_triggered_uni": int(sum(1 for d in diag_hist if d["errprob_use_fisher_uni"])),
                },
            }

        # Verify Qwen4 reproduces sota_benchmark_v4.json
        if dataset.domain in v4_ref_by_domain:
            ref_m = v4_ref_by_domain[dataset.domain]["models"]
            ref_uni = ref_m["FARD v3 (GAM-Sparse Unified)"]
            ref_dz = ref_m["FARD v3 (GAM-Sparse Direct-Zero)"]
            cur_uni = regime_agg["Qwen4-35B-A3B"]["unified"]
            cur_dz = regime_agg["Qwen4-35B-A3B"]["dz"]
            for mk in ("accuracy", "macro_f1", "auroc", "dpd", "eod", "aurc_tstar", "aurc_errprob"):
                assert np.allclose(cur_uni[mk]["values"], ref_uni[mk]["values"], atol=1e-10), (
                    f"Mismatch vs sota_benchmark_v4.json Unified {dataset.domain}.{mk}"
                )
                assert np.allclose(cur_dz[mk]["values"], ref_dz[mk]["values"], atol=1e-10), (
                    f"Mismatch vs sota_benchmark_v4.json DZ {dataset.domain}.{mk}"
                )

        # Paired tests across teacher pairs for both Unified and Direct-Zero branches
        paired_comparisons: dict[str, dict] = {}
        pairs = [
            ("deepseek_vs_qwen4", "DeepSeek-V4.1-Flash", "Qwen4-35B-A3B"),
            ("deepseek_vs_no_teacher", "DeepSeek-V4.1-Flash", "No-Teacher"),
            ("qwen4_vs_no_teacher", "Qwen4-35B-A3B", "No-Teacher"),
        ]
        metrics_spec = [
            ("auroc", False),
            ("dpd", True),
            ("aurc_tstar", True),
            ("aurc_errprob", True),
        ]
        for pair_id, ra, rb in pairs:
            paired_comparisons[pair_id] = {}
            for branch in ("unified", "dz"):
                paired_comparisons[pair_id][branch] = {
                    mk: _paired_stats(
                        regime_agg[ra][branch][mk]["values"],
                        regime_agg[rb][branch][mk]["values"],
                        lower_is_better=lb,
                    )
                    for mk, lb in metrics_spec
                }

        domain_summaries.append(
            {
                "domain": dataset.domain,
                "dataset": dataset.name,
                "n_train_pool": int(len(cached_train_idx)),
                "n_test_pool": int(len(cached_test_idx)),
                "n_seeds": len(SEEDS_10),
                "parse_quality": {
                    "Qwen4-35B-A3B": parse_qwen,
                    "DeepSeek-V4.1-Flash": parse_ds,
                },
                "teacher_diagnostics": teacher_diag,
                "regimes": regime_agg,
                "paired_comparisons": paired_comparisons,
                "elapsed_sec": float(time.time() - t0_dom),
            }
        )
        print(
            f"[{dataset.domain} 10-seed] "
            f"Uni AURC_t*: NoT={regime_agg['No-Teacher']['unified']['aurc_tstar']['mean']:.3f}, "
            f"Qwen4={regime_agg['Qwen4-35B-A3B']['unified']['aurc_tstar']['mean']:.3f}, "
            f"DS={regime_agg['DeepSeek-V4.1-Flash']['unified']['aurc_tstar']['mean']:.3f} | "
            f"DZ AUROC: NoT={regime_agg['No-Teacher']['dz']['auroc']['mean']:.3f}, "
            f"Qwen4={regime_agg['Qwen4-35B-A3B']['dz']['auroc']['mean']:.3f}, "
            f"DS={regime_agg['DeepSeek-V4.1-Flash']['dz']['auroc']['mean']:.3f} ({time.time() - t0_dom:.1f}s)"
        )

    qwen_after = qwen_client.cache_count()
    ds_after = ds_client.cache_count()
    assert qwen_after == qwen_before == 1459, f"Primary Qwen4 cache modified: {qwen_before} -> {qwen_after}!"

    qwen_client.close()
    ds_client.close()

    payload = {
        "benchmark": "Multi-Teacher Sensitivity Audit (FARD v3, 10 seeds)",
        "primary_teacher": "Qwen4-35B-A3B",
        "secondary_teacher": ds_model,
        "secondary_endpoint": ds_base_url,
        "qwen_cache_path": str(qwen_client.cache_path),
        "qwen_cache_count": int(qwen_after),
        "deepseek_cache_path": str(ds_client.cache_path),
        "deepseek_cache_count": int(ds_after),
        "total_train_pool_cases": int(total_train_queries),
        "verified_qwen_matches_v4_json": bool(len(v4_ref_by_domain) == len(DOMAIN_CONFIGS)),
        "elapsed_total_sec": float(time.time() - t0_all),
        "domains": domain_summaries,
    }
    return payload


def _render_markdown(res: dict) -> str:
    lines = [
        "# Multi-Teacher Sensitivity Audit: Qwen4-35B-A3B vs. DeepSeek-V4.1-Flash vs. No-Teacher",
        "",
        f"- Primary teacher cache (`{res['qwen_cache_path']}`): **{res['qwen_cache_count']}** entries (verified untouched).",
        f"- Secondary teacher cache (`{res['deepseek_cache_path']}`): **{res['deepseek_cache_count']}** entries (`{res['secondary_teacher']}`, training pools only: 120 + 100 + 150 = 370 cases).",
        f"- Exact `sota_benchmark_v4.json` reproduction for Qwen4-35B-A3B: **{res['verified_qwen_matches_v4_json']}**.",
        f"- All measured counterfactual sensitivity checks (`cf_max_diff`): **0.0000** across every seed and teacher regime.",
        "",
        "## 1. Teacher Pool Quality & Inter-Teacher Agreement (Cached Training Pools)",
        "",
        "| Domain | $n_{\\mathrm{pool}}$ | Qwen4 AUROC | DeepSeek AUROC | Qwen4 $\\hat{\\sigma}_{\\mathrm{llm}}^2$ (raw / shrunk) | DeepSeek $\\hat{\\sigma}_{\\mathrm{llm}}^2$ (raw / shrunk) | Spearman $r$ | Exact / $\\pm 1$-Bin Match | DeepSeek JSON OK / Fallbacks |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in res["domains"]:
        td = d["teacher_diagnostics"]
        pq = d["parse_quality"]["DeepSeek-V4.1-Flash"]
        lines.append(
            f"| {d['domain']} | {td['n_train_pool']} | {td['qwen4_auroc']:.3f} | {td['deepseek_auroc']:.3f} | "
            f"{td['qwen4_sigma_llm_sq_raw']:.3f} / {td['qwen4_sigma_llm_sq_shrunk']:.3f} | "
            f"{td['deepseek_sigma_llm_sq_raw']:.3f} / {td['deepseek_sigma_llm_sq_shrunk']:.3f} | "
            f"{td['spearman_r']:.3f} | {td['exact_bin_agreement']:.1%} / {td['within_1bin_agreement']:.1%} | "
            f"{pq['json_valid_count']}/{pq['n_cases']} / {pq['fallback_count']} |"
        )

    lines.extend([
        "",
        "## 2. Downstream FARD v3 10-Seed Comparison (Seeds 42..51, `label_smoothing=0.05`)",
        "",
        "| Domain | Branch | Teacher Regime | $\\gamma>0$ Rate | Mean $\\gamma$ | Acc | Macro-F1 | AUROC | DPD | EOD | $\\mathrm{AURC}_{t^*}$ | $\\mathrm{AURC}_{\\mathrm{ErrProb}}$ |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for d in res["domains"]:
        for branch_key, branch_lbl in [("unified", "Unified"), ("dz", "Direct-Zero")]:
            for rname in ["No-Teacher", "Qwen4-35B-A3B", "DeepSeek-V4.1-Flash"]:
                reg = d["regimes"][rname]
                diag = reg["diagnostics"]
                m = reg[branch_key]
                lines.append(
                    f"| {d['domain']} | {branch_lbl} | {rname} | {diag['gamma_nonzero_rate']:.2f} | {diag['mean_gamma']:.2f} | "
                    f"{m['accuracy']['mean']:.3f}+-{m['accuracy']['std']:.3f} | "
                    f"{m['macro_f1']['mean']:.3f}+-{m['macro_f1']['std']:.3f} | "
                    f"{m['auroc']['mean']:.3f}+-{m['auroc']['std']:.3f} | "
                    f"{m['dpd']['mean']:.3f}+-{m['dpd']['std']:.3f} | "
                    f"{m['eod']['mean']:.3f}+-{m['eod']['std']:.3f} | "
                    f"{m['aurc_tstar']['mean']:.3f}+-{m['aurc_tstar']['std']:.3f} | "
                    f"{m['aurc_errprob']['mean']:.3f}+-{m['aurc_errprob']['std']:.3f} |"
                )

    lines.extend([
        "",
        "## 3. Paired Statistical Tests (10 Seeds; Unadjusted Two-Sided $p$)",
        "",
        "| Domain | Comparison | Branch | Metric | Mean A | Mean B | Diff (A-B) | W/T/L | $p_{\\mathrm{ttest}}$ | $p_{\\mathrm{perm,2s}}$ |",
        "|---|---|---|---|---:|---:|---:|---|---:|---:|",
    ])
    for d in res["domains"]:
        for pair_id, pair_lbl in [
            ("deepseek_vs_qwen4", "DeepSeek vs Qwen4"),
            ("deepseek_vs_no_teacher", "DeepSeek vs No-Teacher"),
            ("qwen4_vs_no_teacher", "Qwen4 vs No-Teacher"),
        ]:
            for branch_key, branch_lbl in [("unified", "Unified"), ("dz", "Direct-Zero")]:
                for mk in ("auroc", "dpd", "aurc_tstar"):
                    st = d["paired_comparisons"][pair_id][branch_key][mk]
                    lines.append(
                        f"| {d['domain']} | {pair_lbl} | {branch_lbl} | {mk} | "
                        f"{st['mean_a']:.4f} | {st['mean_b']:.4f} | {st['mean_diff']:+.5f} | "
                        f"{st['wins']}/{st['ties']}/{st['losses']} | {st['p_ttest']:.4f} | {st['p_perm_two_sided']:.4f} |"
                    )
    return "\n".join(lines) + "\n"


def main() -> None:
    res = run_multi_teacher_sensitivity()
    json_path = OUTPUT_DIR / "multi_teacher_sensitivity.json"
    md_path = OUTPUT_DIR / "multi_teacher_sensitivity.md"
    json_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    md_text = _render_markdown(res)
    md_path.write_text(md_text, encoding="utf-8")
    print(f"Saved: {json_path}")
    print(f"Saved: {md_path}")


if __name__ == "__main__":
    main()
