"""Multi-Teacher Sensitivity Audit: Qwen4-35B-A3B vs. DeepSeek-V4.1-Flash vs. Hy4-flash vs. GLM-5.3-Flash vs. No-Teacher (FARD v3, 10 seeds)."""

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
HY4_CACHE_PATH: Path = CACHE_DIR / "llm_cache_hy4.sqlite"
GLM_CACHE_PATH: Path = CACHE_DIR / "llm_cache_glm.sqlite"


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
        extra_payload: dict | None = None,
        min_max_tokens: int = 160,
        missing_key_env_name: str = "SECONDARY_API_KEY",
    ) -> None:
        self._has_live_key = bool(api_key.strip())
        self._missing_key_env_name = missing_key_env_name
        self.min_max_tokens = int(min_max_tokens)
        self.extra_payload = dict(extra_payload) if extra_payload else {}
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
                f"{self._missing_key_env_name} is required to query uncached entries in {self.cache_path.name}."
            )

        import re
        import requests

        payload: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max(int(max_tokens), self.min_max_tokens),
        }
        if self.include_chat_template_kwargs and not enable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if self.extra_payload:
            payload.update(self.extra_payload)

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


def _smoke_test_secondary_client(
    client: _SecondaryCachedClient,
    cfg0: dict,
    tag: str = "Secondary",
) -> _SecondaryCachedClient:
    """Run a 1-case smoke test on Finance cached_train_idx[0] and adjust chat_template_kwargs if rejected."""
    dataset, train_idx, _, few_shot, base_rate = _build_domain_train_prompt_context(cfg0)
    idx0 = int(train_idx[0])
    try:
        lbl, lidx, raw = client.query_verbal_probability(
            scenario=dataset.scenario_desc,
            case_text=dataset.texts[idx0],
            verbal_scale=VERBAL_SCALE,
            enable_thinking=False,
            few_shot_examples=few_shot,
            base_rate=base_rate,
        )
        kwargs_mode = "kept" if client.include_chat_template_kwargs else "stripped"
    except Exception as exc:
        resp_obj = getattr(exc, "response", None)
        if resp_obj is not None and resp_obj.status_code == 400 and client.include_chat_template_kwargs:
            print(
                f"[Smoke Test: {tag}] Endpoint rejected chat_template_kwargs with HTTP 400 ({resp_obj.text[:160]}); "
                "retrying with include_chat_template_kwargs=False."
            )
            client.include_chat_template_kwargs = False
            lbl, lidx, raw = client.query_verbal_probability(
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

    choice = raw.get("choices", [{}])[0]
    content = (choice.get("message", {}).get("content") or "").strip()
    finish_reason = choice.get("finish_reason")
    reasoning_tokens = (raw.get("usage") or {}).get("reasoning_tokens")
    parsed = parse_json_response(content)
    print(
        f"[Smoke Test: {tag}] OK (chat_template_kwargs={kwargs_mode}, finish={finish_reason}, "
        f"reasoning_tokens={reasoning_tokens}, label={lbl!r}, idx={lidx}, "
        f"json_keys={list(parsed.keys())}, cache_count={client.cache_count()})"
    )
    assert finish_reason == "stop", f"[{tag}] Smoke test truncated (finish_reason={finish_reason})"
    assert bool(parsed.get("confidence")), f"[{tag}] Smoke test missing JSON confidence field: {content!r}"
    return client


def _pairwise_agreement(v_a: np.ndarray, v_b: np.ndarray) -> dict:
    sp_r, sp_p = spearmanr(v_a, v_b)
    pe_r, pe_p = pearsonr(v_a, v_b)
    return {
        "spearman_r": float(sp_r) if np.isfinite(sp_r) else 0.0,
        "spearman_p": float(sp_p) if np.isfinite(sp_p) else 1.0,
        "pearson_r": float(pe_r) if np.isfinite(pe_r) else 0.0,
        "pearson_p": float(pe_p) if np.isfinite(pe_p) else 1.0,
        "exact_bin_agreement": float(np.mean(v_a == v_b)),
        "within_1bin_agreement": float(np.mean(np.abs(v_a - v_b) <= 1)),
    }


def _domain_teacher_stats(
    v_qwen: np.ndarray,
    v_ds: np.ndarray,
    v_hy4: np.ndarray,
    v_glm: np.ndarray,
    y_pool: np.ndarray,
) -> dict:
    ds_vs_qwen = _pairwise_agreement(v_ds, v_qwen)
    hy4_vs_qwen = _pairwise_agreement(v_hy4, v_qwen)
    hy4_vs_ds = _pairwise_agreement(v_hy4, v_ds)
    glm_vs_qwen = _pairwise_agreement(v_glm, v_qwen)
    glm_vs_ds = _pairwise_agreement(v_glm, v_ds)
    glm_vs_hy4 = _pairwise_agreement(v_glm, v_hy4)
    return {
        "n_train_pool": int(len(y_pool)),
        "qwen4_auroc": float(roc_auc_score(y_pool, v_qwen)),
        "deepseek_auroc": float(roc_auc_score(y_pool, v_ds)),
        "hy4_auroc": float(roc_auc_score(y_pool, v_hy4)),
        "glm_auroc": float(roc_auc_score(y_pool, v_glm)),
        "qwen4_sigma_llm_sq_raw": float(estimate_teacher_oof_variance(v_qwen, y_pool, seed=42, prior_n0=0.0)),
        "qwen4_sigma_llm_sq_shrunk": float(
            estimate_teacher_oof_variance(v_qwen, y_pool, seed=42, prior_n0=20.0, prior_sigma_sq=1.5)
        ),
        "deepseek_sigma_llm_sq_raw": float(estimate_teacher_oof_variance(v_ds, y_pool, seed=42, prior_n0=0.0)),
        "deepseek_sigma_llm_sq_shrunk": float(
            estimate_teacher_oof_variance(v_ds, y_pool, seed=42, prior_n0=20.0, prior_sigma_sq=1.5)
        ),
        "hy4_sigma_llm_sq_raw": float(estimate_teacher_oof_variance(v_hy4, y_pool, seed=42, prior_n0=0.0)),
        "hy4_sigma_llm_sq_shrunk": float(
            estimate_teacher_oof_variance(v_hy4, y_pool, seed=42, prior_n0=20.0, prior_sigma_sq=1.5)
        ),
        "glm_sigma_llm_sq_raw": float(estimate_teacher_oof_variance(v_glm, y_pool, seed=42, prior_n0=0.0)),
        "glm_sigma_llm_sq_shrunk": float(
            estimate_teacher_oof_variance(v_glm, y_pool, seed=42, prior_n0=20.0, prior_sigma_sq=1.5)
        ),
        "spearman_r": ds_vs_qwen["spearman_r"],
        "spearman_p": ds_vs_qwen["spearman_p"],
        "pearson_r": ds_vs_qwen["pearson_r"],
        "pearson_p": ds_vs_qwen["pearson_p"],
        "exact_bin_agreement": ds_vs_qwen["exact_bin_agreement"],
        "within_1bin_agreement": ds_vs_qwen["within_1bin_agreement"],
        "inter_teacher_agreement": {
            "deepseek_vs_qwen4": ds_vs_qwen,
            "hy4_vs_qwen4": hy4_vs_qwen,
            "hy4_vs_deepseek": hy4_vs_ds,
            "glm_vs_qwen4": glm_vs_qwen,
            "glm_vs_deepseek": glm_vs_ds,
            "glm_vs_hy4": glm_vs_hy4,
        },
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
        min_max_tokens=160,
        missing_key_env_name="DEEPSEEK_API_KEY",
    )
    ds_before = ds_client.cache_count()

    hy4_base_url = os.getenv("HY4_BASE_URL", "https://developer.amd.com.cn/radeon/api/v1").strip()
    hy4_api_key = os.getenv("HY4_API_KEY", "").strip()
    hy4_model = os.getenv("HY4_MODEL", "Hy4-flash").strip()
    hy4_client = _SecondaryCachedClient(
        base_url=hy4_base_url,
        api_key=hy4_api_key,
        model=hy4_model,
        cache_path=HY4_CACHE_PATH,
        timeout=60,
        max_retries=6,
        min_interval_sec=0.20,
        include_chat_template_kwargs=False,
        extra_payload={"reasoning_effort": "none"},
        min_max_tokens=160,
        missing_key_env_name="HY4_API_KEY",
    )
    hy4_before = hy4_client.cache_count()

    glm_base_url = os.getenv("GLM_BASE_URL", "https://developer.amd.com.cn/radeon/api/v1").strip()
    glm_api_key = os.getenv("GLM_API_KEY", "").strip()
    glm_model = os.getenv("GLM_MODEL", "GLM-5.3-Flash").strip()
    glm_client = _SecondaryCachedClient(
        base_url=glm_base_url,
        api_key=glm_api_key,
        model=glm_model,
        cache_path=GLM_CACHE_PATH,
        timeout=120,
        max_retries=6,
        min_interval_sec=0.15,
        include_chat_template_kwargs=False,
        min_max_tokens=2048,
        missing_key_env_name="GLM_API_KEY",
    )

    # 1-case smoke tests on Finance cached_train_idx[0] before querying full 370-case pools
    ds_client = _smoke_test_secondary_client(ds_client, DOMAIN_CONFIGS[0], tag=ds_model)
    hy4_client = _smoke_test_secondary_client(hy4_client, DOMAIN_CONFIGS[0], tag=hy4_model)
    glm_client = _smoke_test_secondary_client(glm_client, DOMAIN_CONFIGS[0], tag=glm_model)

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

        # Query DeepSeek-V4.1-Flash, Hy4-flash, and GLM-5.3-Flash ONLY on cached_train_idx into separate caches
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
        cached_train_v_hy4, _ = collect_llm_verbal_ratings(
            hy4_client,
            ds_dataset,
            cached_train_idx,
            verbal_scale=VERBAL_SCALE,
            max_workers=4,
            enable_thinking=False,
            few_shot_examples=few_shot_examples,
            base_rate=base_rate,
        )
        cached_train_v_glm, _ = collect_llm_verbal_ratings(
            glm_client,
            ds_dataset,
            cached_train_idx,
            verbal_scale=VERBAL_SCALE,
            max_workers=8,
            enable_thinking=False,
            few_shot_examples=few_shot_examples,
            base_rate=base_rate,
        )
        total_train_queries += int(len(cached_train_idx))

        parse_ds = _inspect_verbal_parse_quality(
            ds_client, ds_dataset, cached_train_idx, few_shot_examples, base_rate
        )
        parse_hy4 = _inspect_verbal_parse_quality(
            hy4_client, ds_dataset, cached_train_idx, few_shot_examples, base_rate
        )
        parse_glm = _inspect_verbal_parse_quality(
            glm_client, ds_dataset, cached_train_idx, few_shot_examples, base_rate
        )
        parse_qwen = _inspect_verbal_parse_quality(
            qwen_client, dataset, cached_train_idx, few_shot_examples, base_rate
        )
        teacher_diag = _domain_teacher_stats(
            cached_train_v_qwen,
            cached_train_v_ds,
            cached_train_v_hy4,
            cached_train_v_glm,
            dataset.y[cached_train_idx],
        )

        print(
            f"[{dataset.domain}] n_tr={len(cached_train_idx)} | DS JSON={parse_ds['json_valid_count']}/{parse_ds['n_cases']} "
            f"(fb={parse_ds['fallback_count']}) | Hy4 JSON={parse_hy4['json_valid_count']}/{parse_hy4['n_cases']} "
            f"(fb={parse_hy4['fallback_count']}) | GLM JSON={parse_glm['json_valid_count']}/{parse_glm['n_cases']} "
            f"(fb={parse_glm['fallback_count']}) | Teacher AUROC Qwen={teacher_diag['qwen4_auroc']:.3f}, "
            f"DS={teacher_diag['deepseek_auroc']:.3f}, Hy4={teacher_diag['hy4_auroc']:.3f}, GLM={teacher_diag['glm_auroc']:.3f}"
        )

        # Evaluate 10 seeds identically to sota_benchmark_v4_upgrades.run_part1_highpower_10seeds
        primary_sens = dataset.sensitive_cols[0]
        regimes = {
            "No-Teacher": None,
            "Qwen4-35B-A3B": cached_train_v_qwen,
            "DeepSeek-V4.1-Flash": cached_train_v_ds,
            "Hy4-flash": cached_train_v_hy4,
            "GLM-5.3-Flash": cached_train_v_glm,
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
            ("hy4_vs_qwen4", "Hy4-flash", "Qwen4-35B-A3B"),
            ("glm_vs_qwen4", "GLM-5.3-Flash", "Qwen4-35B-A3B"),
            ("hy4_vs_deepseek", "Hy4-flash", "DeepSeek-V4.1-Flash"),
            ("glm_vs_deepseek", "GLM-5.3-Flash", "DeepSeek-V4.1-Flash"),
            ("glm_vs_hy4", "GLM-5.3-Flash", "Hy4-flash"),
            ("deepseek_vs_no_teacher", "DeepSeek-V4.1-Flash", "No-Teacher"),
            ("hy4_vs_no_teacher", "Hy4-flash", "No-Teacher"),
            ("glm_vs_no_teacher", "GLM-5.3-Flash", "No-Teacher"),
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
                    "Hy4-flash": parse_hy4,
                    "GLM-5.3-Flash": parse_glm,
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
            f"DS={regime_agg['DeepSeek-V4.1-Flash']['unified']['aurc_tstar']['mean']:.3f}, "
            f"Hy4={regime_agg['Hy4-flash']['unified']['aurc_tstar']['mean']:.3f}, "
            f"GLM={regime_agg['GLM-5.3-Flash']['unified']['aurc_tstar']['mean']:.3f} | "
            f"DZ AUROC: NoT={regime_agg['No-Teacher']['dz']['auroc']['mean']:.3f}, "
            f"Qwen4={regime_agg['Qwen4-35B-A3B']['dz']['auroc']['mean']:.3f}, "
            f"DS={regime_agg['DeepSeek-V4.1-Flash']['dz']['auroc']['mean']:.3f}, "
            f"Hy4={regime_agg['Hy4-flash']['dz']['auroc']['mean']:.3f}, "
            f"GLM={regime_agg['GLM-5.3-Flash']['dz']['auroc']['mean']:.3f} ({time.time() - t0_dom:.1f}s)"
        )

    qwen_after = qwen_client.cache_count()
    ds_after = ds_client.cache_count()
    hy4_after = hy4_client.cache_count()
    glm_after = glm_client.cache_count()
    assert qwen_after == qwen_before == 1459, f"Primary Qwen4 cache modified: {qwen_before} -> {qwen_after}!"
    if ds_before == 370:
        assert ds_after == 370, f"Secondary DeepSeek cache modified: {ds_before} -> {ds_after}!"
    if hy4_before == 370:
        assert hy4_after == 370, f"Tertiary Hy4 cache modified: {hy4_before} -> {hy4_after}!"

    qwen_client.close()
    ds_client.close()
    hy4_client.close()
    glm_client.close()

    payload = {
        "benchmark": "Multi-Teacher Sensitivity Audit (FARD v3, 10 seeds)",
        "primary_teacher": "Qwen4-35B-A3B",
        "secondary_teacher": ds_model,
        "tertiary_teacher": hy4_model,
        "quaternary_teacher": glm_model,
        "secondary_endpoint": ds_base_url,
        "tertiary_endpoint": hy4_base_url,
        "quaternary_endpoint": glm_base_url,
        "qwen_cache_path": str(qwen_client.cache_path),
        "qwen_cache_count": int(qwen_after),
        "deepseek_cache_path": str(ds_client.cache_path),
        "deepseek_cache_count": int(ds_after),
        "hy4_cache_path": str(hy4_client.cache_path),
        "hy4_cache_count": int(hy4_after),
        "glm_cache_path": str(glm_client.cache_path),
        "glm_cache_count": int(glm_after),
        "total_train_pool_cases": int(total_train_queries),
        "verified_qwen_matches_v4_json": bool(len(v4_ref_by_domain) == len(DOMAIN_CONFIGS)),
        "elapsed_total_sec": float(time.time() - t0_all),
        "domains": domain_summaries,
    }
    return payload


def _render_markdown(res: dict) -> str:
    lines = [
        "# Multi-Teacher Sensitivity Audit: Four LLM Families vs. No-Teacher",
        "",
        f"- Primary teacher cache (`{res['qwen_cache_path']}`): **{res['qwen_cache_count']}** entries (verified untouched).",
        f"- Secondary teacher cache (`{res['deepseek_cache_path']}`): **{res['deepseek_cache_count']}** entries (`{res['secondary_teacher']}`, 370 training cases).",
        f"- Tertiary teacher cache (`{res['hy4_cache_path']}`): **{res['hy4_cache_count']}** entries (`{res['tertiary_teacher']}`, 370 training cases).",
        f"- Quaternary teacher cache (`{res['glm_cache_path']}`): **{res['glm_cache_count']}** entries (`{res['quaternary_teacher']}`, 370 training cases, native reasoning `max_tokens=2048`).",
        f"- Exact `sota_benchmark_v4.json` reproduction for Qwen4-35B-A3B: **{res['verified_qwen_matches_v4_json']}**.",
        f"- All measured counterfactual sensitivity checks (`cf_max_diff`): **0.0000** across every seed and teacher regime.",
        "",
        "## 1. Teacher Pool Quality & Inter-Teacher Agreement (Cached Training Pools)",
        "",
        "| Domain | $n_{\\mathrm{pool}}$ | AUROC (Q4 / DS / Hy4 / GLM) | Shrunk $\\hat{\\sigma}_{\\mathrm{llm}}^2$ (Q4 / DS / Hy4 / GLM) | Spearman vs Q4 (DS / Hy4 / GLM) | $\\pm 1$-Bin vs Q4 (DS / Hy4 / GLM) | JSON OK / Fallbacks (DS ; Hy4 ; GLM) |",
        "|---|---:|---|---|---|---|---|",
    ]
    for d in res["domains"]:
        td = d["teacher_diagnostics"]
        ita = td["inter_teacher_agreement"]
        pq_ds = d["parse_quality"]["DeepSeek-V4.1-Flash"]
        pq_hy4 = d["parse_quality"]["Hy4-flash"]
        pq_glm = d["parse_quality"]["GLM-5.3-Flash"]
        lines.append(
            f"| {d['domain']} | {td['n_train_pool']} | "
            f"{td['qwen4_auroc']:.3f} / {td['deepseek_auroc']:.3f} / {td['hy4_auroc']:.3f} / {td['glm_auroc']:.3f} | "
            f"{td['qwen4_sigma_llm_sq_shrunk']:.3f} / {td['deepseek_sigma_llm_sq_shrunk']:.3f} / {td['hy4_sigma_llm_sq_shrunk']:.3f} / {td['glm_sigma_llm_sq_shrunk']:.3f} | "
            f"{ita['deepseek_vs_qwen4']['spearman_r']:.3f} / {ita['hy4_vs_qwen4']['spearman_r']:.3f} / {ita['glm_vs_qwen4']['spearman_r']:.3f} | "
            f"{ita['deepseek_vs_qwen4']['within_1bin_agreement']:.1%} / {ita['hy4_vs_qwen4']['within_1bin_agreement']:.1%} / {ita['glm_vs_qwen4']['within_1bin_agreement']:.1%} | "
            f"{pq_ds['json_valid_count']}/{pq_ds['n_cases']} ({pq_ds['fallback_count']}) ; "
            f"{pq_hy4['json_valid_count']}/{pq_hy4['n_cases']} ({pq_hy4['fallback_count']}) ; "
            f"{pq_glm['json_valid_count']}/{pq_glm['n_cases']} ({pq_glm['fallback_count']}) |"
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
            for rname in ["No-Teacher", "Qwen4-35B-A3B", "DeepSeek-V4.1-Flash", "Hy4-flash", "GLM-5.3-Flash"]:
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
            ("hy4_vs_qwen4", "Hy4 vs Qwen4"),
            ("glm_vs_qwen4", "GLM vs Qwen4"),
            ("hy4_vs_deepseek", "Hy4 vs DeepSeek"),
            ("glm_vs_deepseek", "GLM vs DeepSeek"),
            ("glm_vs_hy4", "GLM vs Hy4"),
            ("deepseek_vs_no_teacher", "DeepSeek vs No-Teacher"),
            ("hy4_vs_no_teacher", "Hy4 vs No-Teacher"),
            ("glm_vs_no_teacher", "GLM vs No-Teacher"),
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
