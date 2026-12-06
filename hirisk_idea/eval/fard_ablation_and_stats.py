"""Zero-API deep diagnostics for FARD: paired tests, within-loop weight attribution, sigma_llm^2 sensitivity, and few-label analysis."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit as sigmoid
from scipy.special import logit
from scipy.stats import ttest_rel, wilcoxon
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold, train_test_split

from hirisk_idea.config import OUTPUT_DIR
from hirisk_idea.core import (
    IDEACalibrator,
    aligned_fairness_debias_intervention,
    collect_llm_verbal_ratings,
    compute_laplace_fisher_variance,
    correlated_sample_indices,
    direct_zero_intervention,
    estimate_teacher_oof_variance,
    fit_global_monotonic_calibration,
    sample_wise_fisher_weights,
    select_shared_threshold,
)
from hirisk_idea.data import load_domain_dataset
from hirisk_idea.llm import CachedLLMClient
from hirisk_idea.run_journal_experiments import (
    DOMAIN_CONFIGS,
    SEEDS,
    _eval_with_equal_budget,
)


def _paired_stats(vals_a: list[float], vals_b: list[float], lower_is_better: bool) -> dict:
    """Compute paired t-test, Wilcoxon, exact sign-flip permutation, and win counts."""
    a = np.asarray(vals_a, dtype=float)
    b = np.asarray(vals_b, dtype=float)
    diffs = a - b
    n = len(diffs)

    if lower_is_better:
        wins = int(np.sum(diffs < -1e-12))
        losses = int(np.sum(diffs > 1e-12))
    else:
        wins = int(np.sum(diffs > 1e-12))
        losses = int(np.sum(diffs < -1e-12))
    ties = int(n - wins - losses)

    mean_a = float(np.mean(a))
    std_a = float(np.std(a, ddof=1)) if n > 1 else 0.0
    mean_b = float(np.mean(b))
    std_b = float(np.std(b, ddof=1)) if n > 1 else 0.0
    mean_diff = float(np.mean(diffs))

    if np.allclose(a, b, atol=1e-12):
        p_t = 1.0
        p_w = 1.0
        p_perm_2 = 1.0
        p_perm_1 = 1.0
    else:
        _, pt_raw = ttest_rel(a, b)
        p_t = float(pt_raw) if np.isfinite(pt_raw) else 1.0
        try:
            _, pw_raw = wilcoxon(diffs, zero_method="wilcox")
            p_w = float(pw_raw) if np.isfinite(pw_raw) else 1.0
        except ValueError:
            p_w = 1.0

        perm_means = np.array(
            [float(np.mean(np.asarray(signs, dtype=float) * diffs)) for signs in itertools.product([-1.0, 1.0], repeat=n)],
            dtype=float,
        )
        p_perm_2 = float(np.mean(np.abs(perm_means) >= abs(mean_diff) - 1e-12))
        if lower_is_better:
            p_perm_1 = float(np.mean(perm_means <= mean_diff + 1e-12))
        else:
            p_perm_1 = float(np.mean(perm_means >= mean_diff - 1e-12))

    return {
        "mean_a": mean_a,
        "std_a": std_a,
        "mean_b": mean_b,
        "std_b": std_b,
        "mean_diff": mean_diff,
        "per_seed_diffs": [float(x) for x in diffs],
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "p_ttest": p_t,
        "p_wilcoxon": p_w,
        "p_perm_two_sided": p_perm_2,
        "p_perm_one_sided": p_perm_1,
    }


def _agg_metrics(seed_dicts: list[dict[str, float]]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    keys = list(seed_dicts[0].keys())
    for k in keys:
        vals = np.asarray([d[k] for d in seed_dicts], dtype=float)
        finite = vals[np.isfinite(vals)]
        if len(finite) == 0:
            out[k] = {"mean": None, "std": None, "values": [None for _ in vals]}
        else:
            out[k] = {
                "mean": float(np.nanmean(vals)),
                "std": float(np.nanstd(vals, ddof=1)) if len(finite) > 1 else 0.0,
                "values": [float(v) if np.isfinite(v) else None for v in vals],
            }
    return out


def _fit_fard_stage1_variant(
    X_sub,
    y_sub: np.ndarray,
    v_sub: np.ndarray,
    dataset,
    monotonic_signs: dict[str, int],
    gamma: float,
    seed_local: int,
    mode: str = "fisher",
    perm_seed: int = 0,
    sigma_override: float | None = None,
) -> IDEACalibrator:
    """Fit FARD Stage-1 linear student with fisher, mean_matched, or permuted sample weights."""
    cal0 = IDEACalibrator(
        mode="linear",
        l2_main=0.05,
        em_iters=10,
        monotonic_signs=monotonic_signs,
        enforce_verbal_spacing=False,
    )
    cal0.fit(X_sub, None, dataset.binary_cols, dataset.continuous_cols, y_true=y_sub, label_weight=1.0)
    mod0 = direct_zero_intervention(cal0, dataset.sensitive_cols)
    if gamma <= 0.0:
        return mod0

    sigma_llm_sq = (
        float(sigma_override)
        if sigma_override is not None
        else estimate_teacher_oof_variance(v_sub, y_sub, seed=seed_local)
    )
    v_stu = compute_laplace_fisher_variance(mod0, X_sub, X_sub, dataset.sensitive_cols)
    w_orig = sample_wise_fisher_weights(v_stu, sigma_llm_sq, gamma)

    if mode == "fisher":
        w_i = w_orig
    elif mode == "mean_matched":
        w_i = np.full_like(w_orig, float(np.mean(w_orig)))
    elif mode == "permuted":
        w_i = np.random.default_rng(perm_seed).permutation(w_orig)
    else:
        raise ValueError(f"Unknown weight mode: {mode}")

    cal_f = IDEACalibrator(
        mode="linear",
        l2_main=0.05,
        em_iters=10,
        monotonic_signs=monotonic_signs,
        enforce_verbal_spacing=False,
    )
    cal_f.fit(
        X_sub,
        v_sub,
        dataset.binary_cols,
        dataset.continuous_cols,
        y_true=y_sub,
        label_weight=(1.0 - w_i),
    )
    return direct_zero_intervention(cal_f, dataset.sensitive_cols)


def _run_fard_stage2_variant(
    X_tr,
    y_tr: np.ndarray,
    v_tr: np.ndarray,
    sens_tr: np.ndarray,
    X_te,
    y_te: np.ndarray,
    sens_te: np.ndarray,
    dataset,
    monotonic_signs: dict[str, int],
    seed: int,
    gamma: float,
    mode: str = "fisher",
    perm_base_seed: int = 0,
    sigma_override: float | None = None,
) -> dict[str, float]:
    """Run FARD strictly nested Stage-2 Aligned-Fair + equal-budget evaluation for a given weight mode."""
    def _fit_var(sub):
        X_s = X_tr.iloc[sub].reset_index(drop=True)
        y_s = y_tr[sub]
        v_s = v_tr[sub]
        sens_s = sens_tr[sub]

        n_in_splits = 3 if (np.sum(y_s == 0) >= 3 and np.sum(y_s == 1) >= 3) else 2
        skf_in = StratifiedKFold(n_splits=n_in_splits, shuffle=True, random_state=seed + len(sub))
        oof_s1 = np.zeros(len(X_s), dtype=float)
        for fold_idx, (j_tr, j_va) in enumerate(skf_in.split(X_s, y_s)):
            mod_in = _fit_fard_stage1_variant(
                X_s.iloc[j_tr].reset_index(drop=True),
                y_s[j_tr],
                v_s[j_tr],
                dataset,
                monotonic_signs,
                gamma,
                seed + len(sub),
                mode=mode,
                perm_seed=perm_base_seed + len(sub) * 100 + fold_idx * 17 + len(j_tr),
                sigma_override=sigma_override,
            )
            oof_s1[j_va] = mod_in.predict_logits(X_s.iloc[j_va].reset_index(drop=True))
        ca_s, cb_s = fit_global_monotonic_calibration(oof_s1, y_s)
        t_s, _ = select_shared_threshold(
            sigmoid(ca_s * oof_s1 + cb_s), y_s, sens_s, max_dpd=0.22, use_exact_cutpoints=True
        )
        c0_s = (float(logit(np.clip(t_s, 1e-6, 1.0 - 1e-6))) - cb_s) / max(ca_s, 1e-8)

        stage1_full = _fit_fard_stage1_variant(
            X_s,
            y_s,
            v_s,
            dataset,
            monotonic_signs,
            gamma,
            seed + len(sub),
            mode=mode,
            perm_seed=perm_base_seed + len(sub) * 100 + 999,
            sigma_override=sigma_override,
        )
        mod = aligned_fairness_debias_intervention(
            stage1_full,
            X_s,
            dataset.sensitive_cols,
            X_cov_df=X_s,
            decision_logit_boundary=c0_s,
            cal_a=ca_s,
            cal_b=cb_s,
            eps_dpd=0.10,
            eps_corr=0.15,
        )
        return mod.predict_logits, mod

    m_cal, _, _, _, _ = _eval_with_equal_budget(
        _fit_var, X_tr, y_tr, sens_tr, X_te, y_te, sens_te, seed, use_exact_cutpoints=True
    )
    return {
        "aurc": float(m_cal["aurc"]),
        "auroc": float(m_cal["auroc"]),
        "macro_f1": float(m_cal["macro_f1"]),
        "ece": float(m_cal["ece"]),
        "dpd": float(m_cal["dpd"]),
    }


def _reconstruct_domain_cache_pools(cfg: dict, client: CachedLLMClient):
    """Reproduce exact train/test pools and collect cached verbal ratings with zero new API calls."""
    domain = cfg["domain"]
    dataset = load_domain_dataset(domain)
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

    cache_before = client.cache_count()
    cached_train_verbal, _ = collect_llm_verbal_ratings(
        client, dataset, cached_train_idx, max_workers=1,
        few_shot_examples=few_shot_examples, base_rate=base_rate,
    )
    cached_test_verbal, _ = collect_llm_verbal_ratings(
        client, dataset, cached_test_idx, max_workers=1,
        few_shot_examples=few_shot_examples, base_rate=base_rate,
    )
    cache_after = client.cache_count()
    assert cache_after == cache_before, (
        f"Zero-API violation on {domain}: cache grew {cache_before} -> {cache_after}!"
    )
    return dataset, cached_train_idx, cached_test_idx, cached_train_verbal, cached_test_verbal


def _run_part1_paired_tests(jr_domains: dict) -> dict:
    """Part 1: Comprehensive 5-seed paired significance tests from journal_results.json."""
    fard_key = "HiRisk-IDEA-FARD (Fisher-Adaptive + Aligned-Fair)"
    v3_key = "HiRisk-IDEA v3 (Adaptive + Aligned-Fair)"
    nollm_key = "No-LLM Pure-Label (+Soft-Fair/Cal/t*)"
    v2_key = "HiRisk-IDEA v2 (Soft-Fair +Cal/t*)"

    comparisons = [
        ("FARD vs v3", fard_key, v3_key),
        ("FARD vs No-LLM", fard_key, nollm_key),
        ("FARD vs v2", fard_key, v2_key),
    ]
    metrics_spec = [
        ("aurc", True),
        ("auroc", False),
        ("macro_f1", False),
        ("ece", True),
        ("dpd", True),
    ]

    out: dict = {}
    for dom_key, d_res in jr_domains.items():
        m5 = d_res["models_5seed"]
        dom_out: dict = {}
        for comp_name, ka, kb in comparisons:
            comp_out: dict = {}
            for mkey, lower_better in metrics_spec:
                comp_out[mkey] = _paired_stats(m5[ka][mkey]["values"], m5[kb][mkey]["values"], lower_is_better=lower_better)
            dom_out[comp_name] = comp_out
        out[dom_key] = dom_out
    return out


def _plot_fig7(
    part2_res: dict,
    part3_res: dict,
    part4_res: dict,
    jr_domains: dict,
    out_path: Path,
) -> None:
    plt.rcParams.update({"font.size": 8.8, "axes.titlesize": 9.8, "axes.labelsize": 8.8})
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))

    # Panel A: Within-Loop Attribution Ablation AURC (Finance & Law, gated at selected gamma)
    ax = axes[0]
    doms_a = ["german_credit", "compas"]
    dom_labels_a = ["Finance\n(german_credit)", "Law\n(compas)"]
    bar_specs = [
        ("v3", "v3 (No Fisher)", "#8da0cb"),
        ("fisher", "FARD (Fisher w_i)", "#1b9e77"),
        ("mean_matched", "FARD-MeanMatched", "#fc8d62"),
        ("permuted", "FARD-Permuted (5×)", "#e78ac3"),
    ]
    x_a = np.arange(len(doms_a))
    width = 0.19
    for idx_b, (bkey, blabel, bcol) in enumerate(bar_specs):
        means, stds = [], []
        for dk in doms_a:
            if bkey == "v3":
                st = jr_domains[dk]["models_5seed"]["HiRisk-IDEA v3 (Adaptive + Aligned-Fair)"]["aurc"]
            else:
                st = part2_res[dk]["gated"][bkey]["aurc"]
            means.append(st["mean"])
            stds.append(st["std"])
        xpos = x_a + (idx_b - 1.5) * width
        bars = ax.bar(xpos, means, width, yerr=stds, capsize=3, color=bcol, edgecolor="#222222", linewidth=0.6, label=blabel)
        for bar, mv, sv in zip(bars, means, stds):
            ax.text(bar.get_x() + bar.get_width() / 2.0, mv + sv + 0.006, f"{mv:.3f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    ax.set_xticks(x_a)
    ax.set_xticklabels(dom_labels_a)
    ax.set_ylabel("AURC ↓ (5-Seed Mean ± Std)")
    ax.set_ylim(0.0, 0.395)
    ax.set_title("(A) Sample-Wise Weight Attribution (Gated)")
    ax.legend(fontsize=7.3, frameon=True, loc="upper left")
    ax.grid(axis="y", alpha=0.3)

    # Panel B: sigma_llm^2 Sensitivity Curves (AURC vs sigma_llm^2 + Finance Mean w(x))
    ax = axes[1]
    sigma_grid = part3_res["sigma_grid"]
    dom_styles = [
        ("german_credit", "Finance", "#1b9e77", "o"),
        ("heart_disease", "Healthcare", "#386cb0", "s"),
        ("compas", "Law", "#d95f02", "^"),
    ]
    for dk, dname, col, mk in dom_styles:
        aurcs = [row["aurc"]["mean"] for row in part3_res["domains"][dk]["sweep"]]
        ax.plot(sigma_grid, aurcs, marker=mk, linewidth=2.0, color=col, label=f"{dname} AURC ↓")
        oof_sig = part3_res["domains"][dk]["oof_sigma_llm_sq"]["mean"]
        ax.axvline(oof_sig, color=col, linestyle="--", linewidth=1.1, alpha=0.75)

    ax_r = ax.twinx()
    fin_mw = [row["mean_w"]["mean"] for row in part3_res["domains"]["german_credit"]["sweep"]]
    ax_r.plot(sigma_grid, fin_mw, "k:", linewidth=1.8, label="Finance Mean w(x)")
    ax_r.set_ylabel("Mean Precision Weight w(x) (γ=2)", color="#222222")
    ax_r.set_ylim(0.0, 1.0)

    ax.set_xlabel("Assumed Teacher Noise Variance σ²_llm")
    ax.set_ylabel("AURC ↓ (5-Seed Mean, γ=2.0)")
    ax.set_title("(B) σ²_llm Sensitivity & OOF Variance Anchors")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.2, frameon=True, loc="center right")
    ax.grid(alpha=0.3)

    # Panel C: Few-Label 20% / 50% Unlabeled Weight Share & sigma_llm^2 Instability
    ax = axes[2]
    fracs_unlab = ["0.20", "0.50"]
    dom_order = ["german_credit", "heart_disease", "compas"]
    dom_short = ["Finance", "Healthcare", "Law"]
    x_c = np.arange(len(dom_order) * len(fracs_unlab))
    llm_shares = []
    self_shares = []
    sig_stds = []
    x_labels = []
    for dk, ds_name in zip(dom_order, dom_short):
        for fk in fracs_unlab:
            row = part4_res[dk][fk]
            llm_shares.append(row["mean_w_unlab"]["mean"])
            self_shares.append(row["self_train_weight_share"]["mean"])
            sig_stds.append(row["sigma_llm_sq"]["std"])
            x_labels.append(f"{ds_name}\n{int(round(float(fk)*100))}%")

    ax.bar(x_c, llm_shares, width=0.56, color="#66c2a5", edgecolor="#222222", linewidth=0.6, label="Unlabeled LLM Share E[w_u]")
    ax.bar(x_c, self_shares, width=0.56, bottom=llm_shares, color="#fc8d62", edgecolor="#222222", linewidth=0.6, label="Noisy Student Share 1−E[w_u]")
    ax.set_ylim(0.0, 1.38)
    ax.set_xticks(x_c)
    ax.set_xticklabels(x_labels, fontsize=7.5)
    ax.set_ylabel("Unlabeled Target Weight Share")

    ax_c2 = ax.twinx()
    ax_c2.plot(x_c, sig_stds, "D--", color="#386cb0", linewidth=1.6, markersize=5, label="Std(σ²_llm) across 5 seeds")
    ax_c2.set_ylabel("5-Seed Std of OOF σ²_llm", color="#386cb0")
    ax_c2.set_ylim(0.0, max(sig_stds) * 1.65 if sig_stds else 1.0)

    ax.set_title("(C) Few-Label Mechanism: Noisy Self-Weight & σ²_llm Std")
    hc1, lc1 = ax.get_legend_handles_labels()
    hc2, lc2 = ax_c2.get_legend_handles_labels()
    ax.legend(hc1 + hc2, lc1 + lc2, fontsize=7.0, frameon=True, loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out_dir = Path(OUTPUT_DIR)
    jr_path = out_dir / "journal_results.json"
    jr = json.loads(jr_path.read_text(encoding="utf-8"))
    jr_domains = {d["dataset"]: d for d in jr["domains"]}

    # Part 1: Paired statistical significance tests
    part1_res = _run_part1_paired_tests(jr_domains)

    client = CachedLLMClient()
    part2_res: dict = {}
    part3_domains: dict = {}
    part4_res: dict = {}
    sigma_grid = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]

    for cfg in DOMAIN_CONFIGS:
        domain = cfg["domain"]
        monotonic_signs = dict(cfg.get("monotonic_signs", {}))
        dataset, cached_train_idx, cached_test_idx, cached_train_verbal, cached_test_verbal = (
            _reconstruct_domain_cache_pools(cfg, client)
        )
        primary_sens = dataset.sensitive_cols[0]
        fard_diags = {d["seed"]: d for d in jr_domains[domain]["fard_diagnostics_5seed"]}
        fard_ref_aurc = jr_domains[domain]["models_5seed"]["HiRisk-IDEA-FARD (Fisher-Adaptive + Aligned-Fair)"]["aurc"]["values"]

        # Containers for Part 2
        gated_seed: dict[str, list[dict[str, float]]] = {"fisher": [], "mean_matched": [], "permuted": []}
        forced_seed: dict[str, list[dict[str, float]]] = {"fisher": [], "mean_matched": [], "permuted": []}
        spread_gated_rows: list[dict[str, float]] = []
        spread_forced_rows: list[dict[str, float]] = []

        # Containers for Part 3
        sweep_by_sigma: dict[float, list[dict[str, float]]] = {s_val: [] for s_val in sigma_grid}

        # Containers for Part 4
        fl_diag_by_frac: dict[str, list[dict[str, float]]] = {"0.20": [], "0.50": [], "1.00": []}

        for seed_pos, seed in enumerate(SEEDS):
            tr_pos, _ = train_test_split(
                np.arange(len(cached_train_idx)), test_size=0.15, stratify=dataset.y[cached_train_idx], random_state=seed
            )
            te_pos, _ = train_test_split(
                np.arange(len(cached_test_idx)), test_size=0.15, stratify=dataset.y[cached_test_idx], random_state=seed
            )
            tr_idx = cached_train_idx[np.sort(tr_pos)]
            te_idx = cached_test_idx[np.sort(te_pos)]

            X_tr = dataset.X_df.iloc[tr_idx].reset_index(drop=True)
            y_tr = dataset.y[tr_idx]
            v_tr = cached_train_verbal[np.sort(tr_pos)]
            sens_tr = X_tr[primary_sens].to_numpy(dtype=int)

            X_te = dataset.X_df.iloc[te_idx].reset_index(drop=True)
            y_te = dataset.y[te_idx]
            sens_te = X_te[primary_sens].to_numpy(dtype=int)

            # Weight spread diagnostics on X_tr
            cal0_tr = IDEACalibrator(mode="linear", l2_main=0.05, em_iters=10, monotonic_signs=monotonic_signs, enforce_verbal_spacing=False)
            cal0_tr.fit(X_tr, None, dataset.binary_cols, dataset.continuous_cols, y_true=y_tr, label_weight=1.0)
            mod0_tr = direct_zero_intervention(cal0_tr, dataset.sensitive_cols)
            sig_tr = estimate_teacher_oof_variance(v_tr, y_tr, seed=seed)
            v_stu_tr = compute_laplace_fisher_variance(mod0_tr, X_tr, X_tr, dataset.sensitive_cols)

            def _spread_stats(g_val: float) -> dict[str, float]:
                w_arr = sample_wise_fisher_weights(v_stu_tr, sig_tr, g_val)
                mw = float(np.mean(w_arr))
                sw = float(np.std(w_arr, ddof=1)) if len(w_arr) > 1 else 0.0
                return {
                    "mean_w": mw,
                    "std_w": sw,
                    "min_w": float(np.min(w_arr)),
                    "max_w": float(np.max(w_arr)),
                    "cv_w": float(sw / mw) if mw > 1e-12 else 0.0,
                }

            best_gamma = float(fard_diags[seed]["selected_gamma"])
            spread_gated_rows.append(_spread_stats(best_gamma))
            spread_forced_rows.append(_spread_stats(2.0))

            # Part 2A: Gated Attribution (exact best_gamma)
            m_f_g = _run_fard_stage2_variant(
                X_tr, y_tr, v_tr, sens_tr, X_te, y_te, sens_te, dataset, monotonic_signs, seed, best_gamma, mode="fisher"
            )
            assert abs(m_f_g["aurc"] - fard_ref_aurc[seed_pos]) < 1e-9, (
                f"FARD reproduction mismatch on {domain} seed={seed}: {m_f_g['aurc']} vs {fard_ref_aurc[seed_pos]}"
            )
            m_mm_g = _run_fard_stage2_variant(
                X_tr, y_tr, v_tr, sens_tr, X_te, y_te, sens_te, dataset, monotonic_signs, seed, best_gamma, mode="mean_matched"
            )
            perm_runs_g = [
                _run_fard_stage2_variant(
                    X_tr, y_tr, v_tr, sens_tr, X_te, y_te, sens_te, dataset, monotonic_signs, seed, best_gamma,
                    mode="permuted", perm_base_seed=seed * 100000 + p_idx * 10007,
                )
                for p_idx in range(5)
            ]
            m_pm_g = {k: float(np.mean([r[k] for r in perm_runs_g])) for k in m_f_g.keys()}
            gated_seed["fisher"].append(m_f_g)
            gated_seed["mean_matched"].append(m_mm_g)
            gated_seed["permuted"].append(m_pm_g)

            # Part 2B: Forced-active Attribution (gamma=2.0)
            m_f_2 = _run_fard_stage2_variant(
                X_tr, y_tr, v_tr, sens_tr, X_te, y_te, sens_te, dataset, monotonic_signs, seed, 2.0, mode="fisher"
            )
            m_mm_2 = _run_fard_stage2_variant(
                X_tr, y_tr, v_tr, sens_tr, X_te, y_te, sens_te, dataset, monotonic_signs, seed, 2.0, mode="mean_matched"
            )
            perm_runs_2 = [
                _run_fard_stage2_variant(
                    X_tr, y_tr, v_tr, sens_tr, X_te, y_te, sens_te, dataset, monotonic_signs, seed, 2.0,
                    mode="permuted", perm_base_seed=seed * 200000 + p_idx * 10009,
                )
                for p_idx in range(5)
            ]
            m_pm_2 = {k: float(np.mean([r[k] for r in perm_runs_2])) for k in m_f_2.keys()}
            forced_seed["fisher"].append(m_f_2)
            forced_seed["mean_matched"].append(m_mm_2)
            forced_seed["permuted"].append(m_pm_2)

            # Part 3: sigma_llm^2 sensitivity sweep at gamma=2.0
            for sig_ov in sigma_grid:
                m_sig = _run_fard_stage2_variant(
                    X_tr, y_tr, v_tr, sens_tr, X_te, y_te, sens_te, dataset, monotonic_signs, seed, 2.0,
                    mode="fisher", sigma_override=sig_ov,
                )
                m_sig["mean_w"] = float(np.mean(sample_wise_fisher_weights(v_stu_tr, sig_ov, 2.0)))
                sweep_by_sigma[sig_ov].append(m_sig)

            # Part 4: Few-Label mechanism diagnostic (20% / 50% / 100%)
            n_tr = len(X_tr)
            for lfrac in (0.20, 0.50, 1.00):
                if lfrac >= 1.0 - 1e-9:
                    obs_mask = np.ones(n_tr, dtype=bool)
                else:
                    n_obs = max(8, int(round(lfrac * n_tr)))
                    obs_pos, _ = train_test_split(
                        np.arange(n_tr), train_size=n_obs, stratify=y_tr, random_state=seed + int(round(lfrac * 1000))
                    )
                    obs_mask = np.zeros(n_tr, dtype=bool)
                    obs_mask[np.sort(obs_pos)] = True
                obs_idx = np.where(obs_mask)[0]
                unlab_idx = np.where(~obs_mask)[0]

                X_obs = X_tr.iloc[obs_idx].reset_index(drop=True)
                cal_fl0 = IDEACalibrator(mode="linear", l2_main=0.05, monotonic_signs=monotonic_signs, enforce_verbal_spacing=False)
                cal_fl0.fit(X_obs, None, dataset.binary_cols, dataset.continuous_cols, y_true=y_tr[obs_idx], label_weight=1.0)
                teacher_fl = direct_zero_intervention(cal_fl0, dataset.sensitive_cols)

                sig_fl = estimate_teacher_oof_variance(v_tr[obs_idx], y_tr[obs_idx], seed=seed)
                v_stu_obs = compute_laplace_fisher_variance(teacher_fl, X_obs, X_obs, dataset.sensitive_cols)
                w_obs_fl = sample_wise_fisher_weights(v_stu_obs, sig_fl, gamma=2.0)

                if len(unlab_idx) > 0:
                    X_unlab = X_tr.iloc[unlab_idx].reset_index(drop=True)
                    v_stu_unlab = compute_laplace_fisher_variance(teacher_fl, X_obs, X_unlab, dataset.sensitive_cols)
                    w_unlab_fl = sample_wise_fisher_weights(v_stu_unlab, sig_fl, gamma=2.0)
                    p_stu_unlab = teacher_fl.predict_proba(X_unlab)
                    pure_brier_unlab = float(np.mean((y_tr[unlab_idx].astype(float) - p_stu_unlab) ** 2))
                    iso_fl = IsotonicRegression(y_min=0.02, y_max=0.98, out_of_bounds="clip").fit(v_tr[obs_idx], y_tr[obs_idx])
                    p_llm_unlab = np.asarray(iso_fl.predict(v_tr[unlab_idx]), dtype=float)
                    llm_brier_unlab = float(np.mean((y_tr[unlab_idx].astype(float) - p_llm_unlab) ** 2))
                    mw_u = float(np.mean(w_unlab_fl))
                    self_share = 1.0 - mw_u
                    mv_u = float(np.mean(v_stu_unlab))
                else:
                    mv_u = float("nan")
                    mw_u = float("nan")
                    self_share = float("nan")
                    pure_brier_unlab = float("nan")
                    llm_brier_unlab = float("nan")

                fl_diag_by_frac[f"{lfrac:.2f}"].append(
                    {
                        "n_obs": float(len(obs_idx)),
                        "n_unlab": float(len(unlab_idx)),
                        "sigma_llm_sq": float(sig_fl),
                        "mean_v_stu_obs": float(np.mean(v_stu_obs)),
                        "mean_w_obs": float(np.mean(w_obs_fl)),
                        "mean_v_stu_unlab": mv_u,
                        "mean_w_unlab": mw_u,
                        "self_train_weight_share": self_share,
                        "pure_teacher_brier_unlab": pure_brier_unlab,
                        "llm_iso_brier_unlab": llm_brier_unlab,
                    }
                )

        def _paired_attr(bucket: dict[str, list[dict[str, float]]]) -> dict:
            out_p: dict = {}
            for cmp_label, b_key in [("FARD vs MeanMatched", "mean_matched"), ("FARD vs Permuted", "permuted")]:
                out_p[cmp_label] = {
                    mk: _paired_stats([r[mk] for r in bucket["fisher"]], [r[mk] for r in bucket[b_key]], lower_is_better=lb)
                    for mk, lb in [("aurc", True), ("auroc", False), ("macro_f1", False), ("ece", True)]
                }
            return out_p

        part2_res[domain] = {
            "gated": {k: _agg_metrics(v) for k, v in gated_seed.items()},
            "gated_paired": _paired_attr(gated_seed),
            "gated_weight_spread": _agg_metrics(spread_gated_rows),
            "forced_gamma2": {k: _agg_metrics(v) for k, v in forced_seed.items()},
            "forced_gamma2_paired": _paired_attr(forced_seed),
            "forced_gamma2_weight_spread": _agg_metrics(spread_forced_rows),
        }

        oof_sigs = [float(fard_diags[s]["sigma_llm_sq"]) for s in SEEDS]
        part3_domains[domain] = {
            "oof_sigma_llm_sq": {
                "mean": float(np.mean(oof_sigs)),
                "std": float(np.std(oof_sigs, ddof=1)),
                "values": oof_sigs,
            },
            "sweep": [{"sigma_llm_sq": float(s_val), **_agg_metrics(sweep_by_sigma[s_val])} for s_val in sigma_grid],
        }
        part4_res[domain] = {fk: _agg_metrics(rows) for fk, rows in fl_diag_by_frac.items()}

    cache_total = client.cache_count()
    client.close()
    part3_res = {"sigma_grid": sigma_grid, "domains": part3_domains}

    payload = {
        "cache_entries": int(cache_total),
        "part1_paired_significance": part1_res,
        "part2_attribution_ablation": part2_res,
        "part3_sigma_sensitivity": part3_res,
        "part4_few_label_diagnostics": part4_res,
    }
    out_json = out_dir / "fard_deep_diagnostics.json"
    out_md = out_dir / "fard_deep_diagnostics.md"
    out_fig = out_dir / "fig7_fard_diagnostics.png"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_markdown(payload, out_md)
    _plot_fig7(part2_res, part3_res, part4_res, jr_domains, out_fig)
    print(f"[FARD Deep Diagnostics] cache_entries={cache_total} (zero new API calls!)")
    print(f"Saved JSON: {out_json}")
    print(f"Saved MD: {out_md}")
    print(f"Saved Figure: {out_fig}")


def _write_markdown(payload: dict, out_md: Path) -> None:
    p1 = payload["part1_paired_significance"]
    p2 = payload["part2_attribution_ablation"]
    p3 = payload["part3_sigma_sensitivity"]
    p4 = payload["part4_few_label_diagnostics"]

    lines = [
        "# FARD Deep Diagnostics: Paired Significance, Weight Attribution, σ²_llm Sensitivity & Few-Label Analysis",
        "",
        f"Verified zero new LLM API calls (`cache_entries = {payload['cache_entries']}`).",
        "",
        "## 1. Comprehensive 5-Seed Paired Significance Tests (Exact Sign-Flip Permutation + t-test + Wilcoxon)",
        "",
        "| Domain | Comparison | Metric | FARD | Baseline | Mean Δ (FARD−Base) | Wins/Ties/Losses | p_ttest | p_wilcoxon | p_perm (2-sided / 1-sided) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for dk, comps in p1.items():
        for cname, mdict in comps.items():
            for mk, st in mdict.items():
                lines.append(
                    f"| {dk} | {cname} | {mk} | "
                    f"{st['mean_a']:.3f}±{st['std_a']:.3f} | {st['mean_b']:.3f}±{st['std_b']:.3f} | "
                    f"{st['mean_diff']:+.4f} | {st['wins']}/{st['ties']}/{st['losses']} | "
                    f"{st['p_ttest']:.4f} | {st['p_wilcoxon']:.4f} | "
                    f"{st['p_perm_two_sided']:.4f} / {st['p_perm_one_sided']:.4f} |"
                )

    lines.extend(
        [
            "",
            "## 2. Within-Loop Sample-Wise Attribution Ablation (`FARD` vs `MeanMatched` vs `Permuted`)",
            "",
            "### 2A. Gated at Exact Selected γ (Matches Table 1 & Table 8)",
            "",
            "| Domain | Variant | AURC ↓ | AUROC ↑ | Macro-F1 ↑ | ECE ↓ | Weight Spread (Mean w, CV) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    for dk, blk in p2.items():
        ws = blk["gated_weight_spread"]
        spread_str = f"mean={ws['mean_w']['mean']:.3f}, CV={ws['cv_w']['mean']:.3f}"
        for vk, vlabel in [("fisher", "FARD (Fisher w_i)"), ("mean_matched", "FARD-MeanMatched"), ("permuted", "FARD-Permuted (5×)")]:
            st = blk["gated"][vk]
            lines.append(
                f"| {dk} | {vlabel} | "
                f"{st['aurc']['mean']:.3f}±{st['aurc']['std']:.3f} | "
                f"{st['auroc']['mean']:.3f}±{st['auroc']['std']:.3f} | "
                f"{st['macro_f1']['mean']:.3f}±{st['macro_f1']['std']:.3f} | "
                f"{st['ece']['mean']:.3f}±{st['ece']['std']:.3f} | "
                f"{spread_str if vk == 'fisher' else '—'} |"
            )

    lines.extend(
        [
            "",
            "### 2B. Attribution Paired Significance (Gated & Forced γ=2.0)",
            "",
            "| Regime | Domain | Comparison | AURC Δ (FARD−Base) | Wins | p_ttest | p_perm (2-sided / 1-sided) | AUROC Δ | p_perm (AUROC 2-sided) |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for reg_key, reg_lbl in [("gated_paired", "Gated (γ_sel)"), ("forced_gamma2_paired", "Forced (γ=2.0)")]:
        for dk, blk in p2.items():
            for cname, mdict in blk[reg_key].items():
                sa = mdict["aurc"]
                su = mdict["auroc"]
                lines.append(
                    f"| {reg_lbl} | {dk} | {cname} | "
                    f"{sa['mean_diff']:+.5f} | {sa['wins']}/{sa['ties']}/{sa['losses']} | "
                    f"{sa['p_ttest']:.4f} | {sa['p_perm_two_sided']:.4f} / {sa['p_perm_one_sided']:.4f} | "
                    f"{su['mean_diff']:+.5f} | {su['p_perm_two_sided']:.4f} |"
                )

    lines.extend(
        [
            "",
            "### 2C. Forced-Active Diagnostic (γ = 2.0 across All Domains)",
            "",
            "| Domain | Variant | AURC ↓ | AUROC ↑ | Macro-F1 ↑ | ECE ↓ | Weight Spread (Mean w, Min–Max, CV) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    for dk, blk in p2.items():
        ws = blk["forced_gamma2_weight_spread"]
        spread_str = f"mean={ws['mean_w']['mean']:.3f} [{ws['min_w']['mean']:.3f}, {ws['max_w']['mean']:.3f}], CV={ws['cv_w']['mean']:.3f}"
        for vk, vlabel in [("fisher", "FARD (γ=2.0)"), ("mean_matched", "MeanMatched (γ=2.0)"), ("permuted", "Permuted 5× (γ=2.0)")]:
            st = blk["forced_gamma2"][vk]
            lines.append(
                f"| {dk} | {vlabel} | "
                f"{st['aurc']['mean']:.3f}±{st['aurc']['std']:.3f} | "
                f"{st['auroc']['mean']:.3f}±{st['auroc']['std']:.3f} | "
                f"{st['macro_f1']['mean']:.3f}±{st['macro_f1']['std']:.3f} | "
                f"{st['ece']['mean']:.3f}±{st['ece']['std']:.3f} | "
                f"{spread_str if vk == 'fisher' else '—'} |"
            )

    lines.extend(
        [
            "",
            "## 3. Teacher Noise Variance σ²_llm Sensitivity Sweep (γ = 2.0, 5-Seed Mean ± Std)",
            "",
        ]
    )
    for dk, blk in p3["domains"].items():
        osig = blk["oof_sigma_llm_sq"]
        lines.append(f"**{dk}** — Actual OOF $\\hat{{\\sigma}}_{{\\text{{llm}}}}^2 = {osig['mean']:.3f} \\pm {osig['std']:.3f}$ (seeds: `{[round(x, 3) for x in osig['values']]}`)")
        lines.append("")
        lines.append("| Assumed σ²_llm | Mean w(x) | AURC ↓ | AUROC ↑ | Macro-F1 ↑ | ECE ↓ |")
        lines.append("| :---: | :---: | :---: | :---: | :---: | :---: |")
        for row in blk["sweep"]:
            lines.append(
                f"| {row['sigma_llm_sq']:.2f} | {row['mean_w']['mean']:.3f} | "
                f"{row['aurc']['mean']:.3f}±{row['aurc']['std']:.3f} | "
                f"{row['auroc']['mean']:.3f}±{row['auroc']['std']:.3f} | "
                f"{row['macro_f1']['mean']:.3f}±{row['macro_f1']['std']:.3f} | "
                f"{row['ece']['mean']:.3f}±{row['ece']['std']:.3f} |"
            )
        lines.append("")

    lines.extend(
        [
            "## 4. Few-Label (20% / 50% / 100%) FARD Mechanism Diagnostic",
            "",
            "| Domain | Labeled Frac | n_obs / n_unlab | OOF σ²_llm (Mean ± Std) | Mean v_stu (obs / unlab) | Unlabeled LLM Share E[w_u] | Unlabeled Noisy Self Share 1−E[w_u] | Pure Teacher Brier vs LLM Iso Brier (unlab) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    def _fmt_ms(st: dict, fmt: str = ".3f") -> str:
        if st["mean"] is None:
            return "—"
        return f"{st['mean']:{fmt}}±{st['std']:{fmt}}"

    for dk, fracs in p4.items():
        for fk in ("0.20", "0.50", "1.00"):
            st = fracs[fk]
            n_o = int(round(st["n_obs"]["mean"]))
            n_u = int(round(st["n_unlab"]["mean"]))
            vu = f"{st['mean_v_stu_unlab']['mean']:.3f}" if st["mean_v_stu_unlab"]["mean"] is not None else "—"
            brier_cmp = (
                f"{st['pure_teacher_brier_unlab']['mean']:.3f} vs {st['llm_iso_brier_unlab']['mean']:.3f}"
                if st["pure_teacher_brier_unlab"]["mean"] is not None
                else "—"
            )
            lines.append(
                f"| {dk} | {float(fk):.0%} | {n_o} / {n_u} | "
                f"{_fmt_ms(st['sigma_llm_sq'])} | "
                f"{st['mean_v_stu_obs']['mean']:.3f} / {vu} | "
                f"{_fmt_ms(st['mean_w_unlab'])} | "
                f"{_fmt_ms(st['self_train_weight_share'])} | "
                f"{brier_cmp} |"
            )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
