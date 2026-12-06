"""Correlated empirical sampling and concurrent LLM verbal probability querying."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd

from hirisk_idea.config import VERBAL_SCALE
from hirisk_idea.data.loaders import DomainDataset
from hirisk_idea.llm.client import CachedLLMClient


def correlated_sample_indices(
    X_df: pd.DataFrame,
    n_samples: int,
    seed: int = 42,
    strata_cols: list[str] | None = None,
) -> np.ndarray:
    """Sample indices while preserving joint empirical correlations across key attributes."""
    n_total = len(X_df)
    if n_samples >= n_total:
        return np.arange(n_total, dtype=int)

    rng = np.random.default_rng(seed)

    if strata_cols is None:
        # Select up to 4 informative columns (binary/low-cardinality first, else median-split).
        candidate_cols = [c for c in X_df.columns[:6]]
    else:
        candidate_cols = [c for c in strata_cols if c in X_df.columns]

    if not candidate_cols:
        return np.sort(rng.choice(n_total, size=n_samples, replace=False))

    strata_parts = []
    for col in candidate_cols[:4]:
        vals = X_df[col].to_numpy(dtype=float)
        if len(np.unique(vals)) <= 3:
            strata_parts.append(vals.astype(int).astype(str))
        else:
            med = float(np.median(vals))
            strata_parts.append((vals > med).astype(int).astype(str))

    strata_keys = pd.Series(["|".join(row) for row in zip(*strata_parts)])
    counts = strata_keys.value_counts()

    selected: list[int] = []
    # Proportional allocation across joint strata so empirical covariance is preserved.
    allocations = {}
    fractional = {}
    for key, cnt in counts.items():
        exact = n_samples * (cnt / n_total)
        base = int(np.floor(exact))
        allocations[key] = min(cnt, base)
        fractional[key] = exact - base

    remaining = n_samples - sum(allocations.values())
    for key, _ in sorted(fractional.items(), key=lambda x: x[1], reverse=True):
        if remaining <= 0:
            break
        if allocations[key] < counts[key]:
            allocations[key] += 1
            remaining -= 1

    for key, k_take in allocations.items():
        if k_take <= 0:
            continue
        pool = np.flatnonzero((strata_keys == key).to_numpy())
        chosen = rng.choice(pool, size=k_take, replace=False)
        selected.extend(chosen.tolist())

    if len(selected) < n_samples:
        used = set(selected)
        leftover = np.array([i for i in range(n_total) if i not in used], dtype=int)
        extra = rng.choice(leftover, size=n_samples - len(selected), replace=False)
        selected.extend(extra.tolist())

    return np.sort(np.array(selected[:n_samples], dtype=int))


def collect_llm_verbal_ratings(
    client: CachedLLMClient,
    dataset: DomainDataset,
    indices: np.ndarray | list[int],
    verbal_scale: list[str] = VERBAL_SCALE,
    max_workers: int = 4,
    enable_thinking: bool = False,
    few_shot_examples: list[tuple[str, int]] | None = None,
    base_rate: float | None = None,
    debias_sensitive_names: list[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Query cached LLM verbal confidence labels for selected dataset indices."""
    idx_list = [int(i) for i in indices]
    results: dict[int, tuple[str, int]] = {}

    def _query_one(pos: int, row_idx: int) -> tuple[int, str, int]:
        label, label_idx, _ = client.query_verbal_probability(
            scenario=dataset.scenario_desc,
            case_text=dataset.texts[row_idx],
            verbal_scale=verbal_scale,
            enable_thinking=enable_thinking,
            few_shot_examples=few_shot_examples,
            base_rate=base_rate,
            debias_sensitive_names=debias_sensitive_names,
        )
        return pos, label, label_idx

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_query_one, pos, r_idx) for pos, r_idx in enumerate(idx_list)]
        for fut in as_completed(futures):
            pos, label, label_idx = fut.result()
            results[pos] = (label, label_idx)

    labels = [results[pos][0] for pos in range(len(idx_list))]
    label_indices = np.array([results[pos][1] for pos in range(len(idx_list))], dtype=int)
    return label_indices, labels
