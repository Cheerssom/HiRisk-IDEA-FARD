"""End-to-end pilot experiment comparing White-box LR, Black-box LLM, Vanilla IDEA, and HiRisk-IDEA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from hirisk_idea.config import MODEL_NAME, OUTPUT_DIR, VERBAL_PRIOR_CENTERS
from hirisk_idea.core import (
    IDEACalibrator,
    SplitConformalGate,
    collect_llm_verbal_ratings,
    correlated_sample_indices,
    direct_zero_intervention,
    orthogonal_proxy_debias_intervention,
)
from hirisk_idea.data import load_domain_dataset
from hirisk_idea.eval import compute_all_metrics
from hirisk_idea.llm import CachedLLMClient


def _flip_sensitive(df, sensitive_cols: list[str]):
    flipped = df.copy()
    for col in sensitive_cols:
        if col in flipped.columns:
            flipped[col] = 1.0 - flipped[col].astype(float)
    return flipped


def run_pilot(
    domain: str = "german_credit",
    n_train: int = 60,
    n_test: int = 60,
    seed: int = 42,
    max_workers: int = 4,
) -> dict:
    """Run an end-to-end cross-domain pilot and save JSON results."""
    dataset = load_domain_dataset(domain)
    idx_all = np.arange(len(dataset.X_df))

    idx_train_pool, idx_rest = train_test_split(
        idx_all, test_size=0.40, stratify=dataset.y, random_state=seed
    )
    idx_cal, idx_test_pool = train_test_split(
        idx_rest, test_size=0.60, stratify=dataset.y[idx_rest], random_state=seed
    )

    X_train_pool = dataset.X_df.iloc[idx_train_pool].reset_index(drop=True)
    y_train_pool = dataset.y[idx_train_pool]

    rel_train = correlated_sample_indices(
        X_train_pool,
        n_samples=min(n_train, len(X_train_pool)),
        seed=seed,
        strata_cols=dataset.sensitive_cols + dataset.binary_cols[:2],
    )
    train_idx = idx_train_pool[rel_train]
    X_train = dataset.X_df.iloc[train_idx].reset_index(drop=True)
    y_train = dataset.y[train_idx]

    X_cal = dataset.X_df.iloc[idx_cal].reset_index(drop=True)
    y_cal = dataset.y[idx_cal]

    if n_test < len(idx_test_pool):
        _, test_sub_pos = train_test_split(
            np.arange(len(idx_test_pool)),
            test_size=n_test,
            stratify=dataset.y[idx_test_pool],
            random_state=seed,
        )
        test_idx = idx_test_pool[np.sort(test_sub_pos)]
    else:
        test_idx = idx_test_pool

    X_test = dataset.X_df.iloc[test_idx].reset_index(drop=True)
    y_test = dataset.y[test_idx]
    primary_sens = dataset.sensitive_cols[0]
    sens_test = X_test[primary_sens].to_numpy(dtype=int)

    # Select 4 balanced few-shot examples from unused training pool (disjoint from train_idx/cal/test)
    unused_pool = np.setdiff1d(idx_train_pool, train_idx)
    rng = np.random.default_rng(seed)
    pos_pool = unused_pool[dataset.y[unused_pool] == 1]
    neg_pool = unused_pool[dataset.y[unused_pool] == 0]
    fs_pos = rng.choice(pos_pool, size=min(2, len(pos_pool)), replace=False) if len(pos_pool) else np.array([], dtype=int)
    fs_neg = rng.choice(neg_pool, size=min(2, len(neg_pool)), replace=False) if len(neg_pool) else np.array([], dtype=int)
    fs_indices = np.concatenate([fs_pos, fs_neg]).astype(int)
    few_shot_examples = [(dataset.texts[int(i)], int(dataset.y[int(i)])) for i in fs_indices]
    base_rate = float(np.mean(y_train_pool))

    client = CachedLLMClient()
    print(f"[{dataset.domain} / {dataset.name}] Querying {MODEL_NAME} for {len(train_idx)} train + {len(test_idx)} test samples...")
    verbal_train_idx, _ = collect_llm_verbal_ratings(
        client,
        dataset,
        train_idx,
        max_workers=max_workers,
        few_shot_examples=few_shot_examples,
        base_rate=base_rate,
    )
    verbal_test_idx, _ = collect_llm_verbal_ratings(
        client,
        dataset,
        test_idx,
        max_workers=max_workers,
        few_shot_examples=few_shot_examples,
        base_rate=base_rate,
    )
    cache_total = client.cache_count()
    client.close()

    # 1. White-box Logistic Regression baseline (sample-matched supervised baseline)
    scaler = StandardScaler()
    X_tr_lr = scaler.fit_transform(X_train.to_numpy(dtype=float))
    X_te_lr = scaler.transform(X_test.to_numpy(dtype=float))
    lr = LogisticRegression(max_iter=1000, random_state=seed)
    lr.fit(X_tr_lr, y_train)
    probs_lr = lr.predict_proba(X_te_lr)[:, 1]

    # 2. Black-box LLM baseline (raw verbal confidence mapped to prior centers)
    priors = np.asarray(VERBAL_PRIOR_CENTERS, dtype=float)
    probs_llm = priors[verbal_test_idx]

    # 3. Vanilla IDEA (Binary + Grounded EM) & Direct Zeroing intervention
    vanilla_idea = IDEACalibrator(mode="binary", l1_inter=0.05, l2_inter=0.50, l2_main=0.05, em_iters=10)
    vanilla_idea.fit(X_train, verbal_train_idx, dataset.binary_cols, dataset.continuous_cols, y_true=y_train)
    probs_vanilla_raw = vanilla_idea.predict_proba(X_test)

    vanilla_zero = direct_zero_intervention(vanilla_idea, dataset.sensitive_cols)
    probs_vanilla_zero = vanilla_zero.predict_proba(X_test)

    # 4. HiRisk-IDEA (Mixed Continuous Basis + Grounded EM) & Orthogonal Proxy Debiasing
    hirisk_idea = IDEACalibrator(mode="mixed", l1_inter=0.05, l2_inter=0.50, l2_main=0.05, em_iters=10)
    hirisk_idea.fit(X_train, verbal_train_idx, dataset.binary_cols, dataset.continuous_cols, y_true=y_train)
    probs_hirisk_raw = hirisk_idea.predict_proba(X_test)

    hirisk_ortho = orthogonal_proxy_debias_intervention(
        hirisk_idea, X_train, dataset.sensitive_cols, X_cov_df=X_train_pool
    )
    probs_hirisk_ortho = hirisk_ortho.predict_proba(X_test)

    # Verify exact counterfactual invariance to sensitive attribute flips
    X_test_flipped = _flip_sensitive(X_test, dataset.sensitive_cols)
    cf_diff_vanilla = float(np.max(np.abs(probs_vanilla_zero - vanilla_zero.predict_proba(X_test_flipped))))
    cf_diff_hirisk = float(np.max(np.abs(probs_hirisk_ortho - hirisk_ortho.predict_proba(X_test_flipped))))

    # 5. Split Conformal Abstention Gate on debiased HiRisk-IDEA
    probs_cal = hirisk_ortho.predict_proba(X_cal)
    conformal_results = {}
    for alpha in (0.10, 0.15):
        gate = SplitConformalGate(alpha=alpha).fit(probs_cal, y_cal)
        conformal_results[f"alpha_{alpha:.2f}"] = gate.evaluate(probs_hirisk_ortho, y_test)

    models_eval = {
        "LogisticRegression (Supervised)": compute_all_metrics(y_test, probs_lr, sens_test),
        f"BlackBox LLM ({MODEL_NAME})": compute_all_metrics(y_test, probs_llm, sens_test),
        "Vanilla IDEA (Raw)": compute_all_metrics(y_test, probs_vanilla_raw, sens_test),
        "Vanilla IDEA + Direct Zero": compute_all_metrics(y_test, probs_vanilla_zero, sens_test),
        "HiRisk-IDEA (Mixed Raw)": compute_all_metrics(y_test, probs_hirisk_raw, sens_test),
        "HiRisk-IDEA + Ortho Debias": compute_all_metrics(y_test, probs_hirisk_ortho, sens_test),
    }

    summary = {
        "dataset": dataset.name,
        "domain": dataset.domain,
        "model_name": MODEL_NAME,
        "n_train": int(len(X_train)),
        "n_cal": int(len(X_cal)),
        "n_test": int(len(X_test)),
        "primary_sensitive_col": primary_sens,
        "cache_entries": cache_total,
        "calibrated_verbal_centers": [round(float(v), 4) for v in hirisk_idea.verbal_centers_],
        "counterfactual_flip_max_diff": {
            "vanilla_zero": cf_diff_vanilla,
            "hirisk_ortho": cf_diff_hirisk,
        },
        "models": models_eval,
        "conformal_gates": conformal_results,
        "top_weights_hirisk_raw": hirisk_idea.get_factor_weights(top_k=8),
        "top_weights_hirisk_ortho": hirisk_ortho.get_factor_weights(top_k=8),
    }

    out_path = Path(OUTPUT_DIR) / f"pilot_{dataset.name}.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    _print_report(summary, out_path)
    return summary


def _print_report(summary: dict, out_path: Path) -> None:
    print("\n=== Pilot Results:", summary["domain"], f"({summary['dataset']}) ===", flush=True)
    header = f"{'Model':32s} | {'Acc':>6s} | {'F1':>6s} | {'AUROC':>6s} | {'ECE':>6s} | {'DPD':>6s} | {'EOD':>6s} | {'ProxyR':>6s}"
    print(header)
    print("-" * len(header))
    for name, m in summary["models"].items():
        print(
            f"{name:32s} | {m['accuracy']:6.3f} | {m['macro_f1']:6.3f} | {m['auroc']:6.3f} | "
            f"{m['ece']:6.3f} | {m['dpd']:6.3f} | {m['eod']:6.3f} | {m['proxy_leakage']:6.3f}"
        )

    print("\n--- Counterfactual Invariance Check (max |p(x) - p(x_flipped)|) ---")
    cf = summary["counterfactual_flip_max_diff"]
    print(f"Vanilla IDEA + Direct Zero: {cf['vanilla_zero']:.8f}")
    print(f"HiRisk-IDEA + Ortho Debias: {cf['hirisk_ortho']:.8f}")

    print("\n--- Split Conformal Abstention Gate (HiRisk-IDEA + Ortho Debias) ---")
    for key, cm in summary["conformal_gates"].items():
        print(
            f"{key}: coverage={cm['conformal_coverage']:.3f}, "
            f"abstain={cm['abstain_rate']:.3f}, "
            f"base_acc={cm['base_accuracy']:.3f} -> selective_acc={cm['selective_accuracy']:.3f}, "
            f"AURC={cm['aurc']:.3f}"
        )
    print(f"\nSaved JSON report to: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HiRisk-IDEA cross-domain pilot experiment.")
    parser.add_argument(
        "--domain",
        type=str,
        default="german_credit",
        choices=["german_credit", "heart_disease", "compas"],
        help="Benchmark domain to run.",
    )
    parser.add_argument("--n-train", type=int, default=60, help="Number of correlated LLM training samples.")
    parser.add_argument("--n-test", type=int, default=60, help="Number of test samples.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--max-workers", type=int, default=4, help="Concurrent API workers.")
    args = parser.parse_args()
    run_pilot(
        domain=args.domain,
        n_train=args.n_train,
        n_test=args.n_test,
        seed=args.seed,
        max_workers=args.max_workers,
    )


if __name__ == "__main__":
    main()
