"""Zero-API External SOTA v3 Benchmark: TabPFN v2 + Large-Scale Disjoint Folktables ACSIncome."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import time
import warnings

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import matplotlib.pyplot as plt
import numpy as np
import torch
from catboost import CatBoostClassifier
from fairlearn.reductions import DemographicParity, ExponentiatedGradient
from huggingface_hub import hf_hub_download
from interpret.glassbox import ExplainableBoostingClassifier
from lightgbm import LGBMClassifier
from scipy.special import expit as sigmoid
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNClassifier
from xgboost import XGBClassifier

from hirisk_idea.config import OUTPUT_DIR
from hirisk_idea.core import (
    IDEACalibrator,
    aligned_fairness_debias_intervention,
    compute_aurc,
    direct_zero_intervention,
    empirical_bernstein_ucb,
    fit_global_monotonic_calibration,
    select_shared_threshold,
)
from hirisk_idea.data import load_acs_income
from hirisk_idea.eval import compute_all_metrics
from hirisk_idea.eval.fard_ablation_and_stats import (
    _agg_metrics,
    _paired_stats,
    _reconstruct_domain_cache_pools,
)
from hirisk_idea.llm import CachedLLMClient
from hirisk_idea.run_journal_experiments import DOMAIN_CONFIGS, SEEDS, _eval_with_equal_budget


def _drop_sens(df, sensitive_cols: list[str]):
    drop_cols = [c for c in sensitive_cols if c in df.columns]
    return df.drop(columns=drop_cols) if drop_cols else df


def _flip_sensitive_df(df, sensitive_cols: list[str]):
    out = df.copy()
    for scol in sensitive_cols:
        if scol in out.columns:
            out[scol] = 1.0 - out[scol].astype(float)
    return out


def _resolve_tabpfn_checkpoint() -> str:
    """Resolve locally cached TabPFN v2.0 checkpoint (or download cleanly without auth)."""
    try:
        return hf_hub_download(
            repo_id="Prior-Labs/TabPFN-v2-clf",
            filename="tabpfn-v2-classifier.ckpt",
            local_files_only=True,
        )
    except Exception:
        return hf_hub_download(
            repo_id="Prior-Labs/TabPFN-v2-clf",
            filename="tabpfn-v2-classifier.ckpt",
        )


def _fit_tabpfn_logits(
    X_sub_df,
    y_sub: np.ndarray,
    sensitive_cols: list[str],
    ckpt_path: str,
    drop_s: bool,
):
    """Fit TabPFN v2 on CUDA and return a dataframe-to-logit callable."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df_s = _drop_sens(X_sub_df, sensitive_cols) if drop_s else X_sub_df
    clf = TabPFNClassifier(device=device, model_path=ckpt_path)
    clf.fit(df_s.to_numpy(dtype=np.float32), y_sub)

    def _pred(df) -> np.ndarray:
        d_in = _drop_sens(df, sensitive_cols) if drop_s else df
        probs = clf.predict_proba(d_in.to_numpy(dtype=np.float32))[:, 1]
        return logit(np.clip(probs, 1e-4, 1.0 - 1e-4))

    return _pred, clf


def _eval_and_assert_external(
    name: str,
    fit_fn,
    X_tr,
    y_tr: np.ndarray,
    sens_tr: np.ndarray,
    X_te,
    y_te: np.ndarray,
    sens_te: np.ndarray,
    X_te_flip,
    seed: int,
    is_cf0: bool,
) -> tuple[dict[str, float], np.ndarray, float]:
    """Run equal-budget OOF Platt + exact-cutpoint t* eval and check bit-level CF=0."""
    m_cal, _, p_te_cal, t_star, _ = _eval_with_equal_budget(
        fit_fn, X_tr, y_tr, sens_tr, X_te, y_te, sens_te, seed, use_exact_cutpoints=True
    )
    pred_fn_full, model_obj = fit_fn(np.arange(len(X_tr)))
    z_orig = pred_fn_full(X_te)
    z_flip = pred_fn_full(X_te_flip)
    if is_cf0:
        assert np.allclose(z_orig, z_flip, atol=1e-12), f"{name} violated CF=0!"
        m_cal["cf_max_diff"] = 0.0
    else:
        p1 = sigmoid(z_orig)
        p2 = sigmoid(z_flip)
        m_cal["cf_max_diff"] = float(np.max(np.abs(p1 - p2)))
    del model_obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return m_cal, p_te_cal, float(t_star)


def _idea_priors_for_n(n_obs: int) -> dict[str, float]:
    """Scale prior penalties inversely with sample size N to keep effective Bayesian prior precision invariant."""
    n = float(max(1, n_obs))
    return {
        "l2_main": 5.0 / n,
        "l2_hinge": 10.0 / n,
        "l2_inter": 20.0 / n,
        "l1_inter": 2.0 / n,
    }


def _select_acsincome_basis_mode(X_tr, y_tr: np.ndarray, dataset, seed: int) -> str:
    """Strictly inside X_tr, select between linear and additive_hinge via 3-fold OOF Brier."""
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    brier_by_mode: dict[str, float] = {}
    for mode in ("linear", "additive_hinge"):
        oof_z = np.zeros(len(X_tr), dtype=float)
        for in_tr, in_va in skf.split(X_tr, y_tr):
            X_s = X_tr.iloc[in_tr].reset_index(drop=True)
            cal = IDEACalibrator(
                mode=mode,
                **_idea_priors_for_n(len(X_s)),
                em_iters=10,
                monotonic_signs={},
                enforce_verbal_spacing=False,
            )
            cal.fit(
                X_s,
                None,
                dataset.binary_cols,
                dataset.continuous_cols,
                y_true=y_tr[in_tr],
                label_weight=1.0,
            )
            mod = direct_zero_intervention(cal, dataset.sensitive_cols)
            oof_z[in_va] = mod.predict_logits(X_tr.iloc[in_va].reset_index(drop=True))
        ca, cb = fit_global_monotonic_calibration(oof_z, y_tr)
        oof_p = sigmoid(ca * oof_z + cb)
        brier_by_mode[mode] = float(np.mean((y_tr.astype(float) - oof_p) ** 2))

    return "additive_hinge" if brier_by_mode["additive_hinge"] < brier_by_mode["linear"] - 1e-4 else "linear"


def _eb_pair_summary(
    name: str,
    y_cert: np.ndarray,
    p_a: np.ndarray,
    t_a: float,
    p_b: np.ndarray,
    t_b: float,
    delta: float = 0.05,
) -> dict[str, float]:
    """Compute Maurer-Pontil Empirical-Bernstein bounds on paired Brier & 0-1 loss diffs."""
    brier_a = (y_cert.astype(float) - p_a) ** 2
    brier_b = (y_cert.astype(float) - p_b) ** 2
    d_brier = brier_a - brier_b
    eb_ucb_brier = empirical_bernstein_ucb(d_brier, delta=delta, value_range=2.0)

    err_a = ((p_a >= t_a).astype(int) != y_cert).astype(float)
    err_b = ((p_b >= t_b).astype(int) != y_cert).astype(float)
    d_err = err_a - err_b
    eb_ucb_err = empirical_bernstein_ucb(d_err, delta=delta, value_range=2.0)

    return {
        "pair": name,
        "n_cert": int(len(y_cert)),
        "delta": float(delta),
        "mean_brier_diff": float(np.mean(d_brier)),
        "var_brier_diff": float(np.var(d_brier, ddof=1)),
        "eb_radius_brier": float(eb_ucb_brier - np.mean(d_brier)),
        "eb_ucb_brier": float(eb_ucb_brier),
        "mean_err01_diff": float(np.mean(d_err)),
        "var_err01_diff": float(np.var(d_err, ddof=1)),
        "eb_radius_01": float(eb_ucb_err - np.mean(d_err)),
        "eb_ucb_01": float(eb_ucb_err),
    }


def run_part1_small_domains_tabpfn(
    client: CachedLLMClient,
    v2_json_path: Path,
    ckpt_path: str,
) -> list[dict]:
    """Part 1: Add TabPFN-v2 & TabPFN-v2-CF0 on exact splits from sota_benchmark_v2.json."""
    v2_payload = json.loads(v2_json_path.read_text(encoding="utf-8"))
    v2_by_dom = {d["domain"]: d for d in v2_payload["domains"]}

    merged_domains: list[dict] = []
    metric_keys_keep = [
        "accuracy",
        "macro_f1",
        "auroc",
        "ece",
        "brier",
        "dpd",
        "eod",
        "aurc",
        "cf_max_diff",
    ]

    for cfg in DOMAIN_CONFIGS:
        t0_dom = time.time()
        dataset, cached_train_idx, cached_test_idx, _, _ = _reconstruct_domain_cache_pools(cfg, client)
        primary_sens = dataset.sensitive_cols[0]

        tab_full_seeds: list[dict[str, float]] = []
        tab_cf0_seeds: list[dict[str, float]] = []

        for seed in SEEDS:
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
            tr_idx = cached_train_idx[np.sort(tr_pos)]
            te_idx = cached_test_idx[np.sort(te_pos)]

            X_tr = dataset.X_df.iloc[tr_idx].reset_index(drop=True)
            y_tr = dataset.y[tr_idx]
            sens_tr = X_tr[primary_sens].to_numpy(dtype=int)

            X_te = dataset.X_df.iloc[te_idx].reset_index(drop=True)
            y_te = dataset.y[te_idx]
            sens_te = X_te[primary_sens].to_numpy(dtype=int)
            X_te_flip = _flip_sensitive_df(X_te, dataset.sensitive_cols)

            m_full, _, _ = _eval_and_assert_external(
                "TabPFN-v2 (+Cal/t*)",
                lambda sub: _fit_tabpfn_logits(X_tr.iloc[sub], y_tr[sub], dataset.sensitive_cols, ckpt_path, False),
                X_tr,
                y_tr,
                sens_tr,
                X_te,
                y_te,
                sens_te,
                X_te_flip,
                seed,
                is_cf0=False,
            )
            m_cf0, _, _ = _eval_and_assert_external(
                "TabPFN-v2-CF0 (Drop-S +Cal/t*)",
                lambda sub: _fit_tabpfn_logits(X_tr.iloc[sub], y_tr[sub], dataset.sensitive_cols, ckpt_path, True),
                X_tr,
                y_tr,
                sens_tr,
                X_te,
                y_te,
                sens_te,
                X_te_flip,
                seed,
                is_cf0=True,
            )
            tab_full_seeds.append({k: m_full[k] for k in metric_keys_keep})
            tab_cf0_seeds.append({k: m_cf0[k] for k in metric_keys_keep})

        v2_dom = v2_by_dom[dataset.domain]
        models_merged: dict[str, dict] = {}
        for mname, st in v2_dom["models_5seed"].items():
            models_merged[mname] = st
            if mname == "Fairlearn-EG (LightGBM, DP<=0.10, CF=0)":
                models_merged["TabPFN-v2 (+Cal/t*)"] = _agg_metrics(tab_full_seeds)
                models_merged["TabPFN-v2-CF0 (Drop-S +Cal/t*)"] = _agg_metrics(tab_cf0_seeds)

        f2_key = "HiRisk-IDEA-FARD v2 (GAM + EB-Shrink, Std Conf)"
        paired_vs_fard_v2 = dict(v2_dom["paired_vs_fard_v2"])
        for tkey in ("TabPFN-v2 (+Cal/t*)", "TabPFN-v2-CF0 (Drop-S +Cal/t*)"):
            paired_vs_fard_v2[tkey] = {
                mk: _paired_stats(
                    models_merged[f2_key][mk]["values"],
                    models_merged[tkey][mk]["values"],
                    lower_is_better=lb,
                )
                for mk, lb in [("aurc", True), ("auroc", False), ("dpd", True), ("eod", True)]
            }

        f2_auc = models_merged[f2_key]["auroc"]["mean"]
        f2_aurc = models_merged[f2_key]["aurc"]["mean"]
        f2_dpd = models_merged[f2_key]["dpd"]["mean"]
        strict_dom = 0
        nondom_cf0 = True
        for mname, st in models_merged.items():
            if mname == f2_key:
                continue
            b_auc, b_aurc, b_dpd, b_cf = (
                st["auroc"]["mean"],
                st["aurc"]["mean"],
                st["dpd"]["mean"],
                st["cf_max_diff"]["mean"],
            )
            if (f2_auc >= b_auc - 1e-6 and f2_aurc <= b_aurc + 1e-6 and f2_dpd <= b_dpd + 1e-6) and (
                f2_auc > b_auc + 1e-6 or f2_aurc < b_aurc - 1e-6 or f2_dpd < b_dpd - 1e-6
            ):
                strict_dom += 1
            if (
                (b_auc >= f2_auc and b_aurc <= f2_aurc and b_dpd <= f2_dpd)
                and (b_auc > f2_auc or b_aurc < f2_aurc or b_dpd < f2_dpd)
                and b_cf < 1e-9
            ):
                nondom_cf0 = False

        merged_domains.append(
            {
                "domain": dataset.domain,
                "dataset": dataset.name,
                "models_5seed": models_merged,
                "paired_vs_fard_v2": paired_vs_fard_v2,
                "pareto_summary": {
                    "strictly_dominated_models": strict_dom,
                    "nondominated_among_cf0": nondom_cf0,
                    "total_competitors": len(models_merged) - 1,
                },
            }
        )
        print(
            f"[Part 1: {dataset.domain}] TabPFN-v2 AURC={models_merged['TabPFN-v2 (+Cal/t*)']['aurc']['mean']:.3f}, "
            f"TabPFN-v2-CF0 AURC={models_merged['TabPFN-v2-CF0 (Drop-S +Cal/t*)']['aurc']['mean']:.3f} "
            f"({time.time() - t0_dom:.1f}s)"
        )

    return merged_domains


def run_part2_acsincome(ckpt_path: str, existing_acs: dict | None = None) -> dict:
    """Part 2: Large-scale Folktables ACSIncome across 5 disjoint cohorts + disjoint n_cert=3000 EB check."""
    t0_all = time.time()
    dataset = load_acs_income()
    primary_sens = dataset.sensitive_cols[0]
    perm = np.random.default_rng(2026).permutation(len(dataset.y))
    assert len(np.unique(perm[:23000])) == 23000, "Index slice must be strictly disjoint!"

    cert_idx = perm[20000:23000]
    X_cert = dataset.X_df.iloc[cert_idx].reset_index(drop=True)
    y_cert = dataset.y[cert_idx]

    per_cohort: dict[str, list[dict[str, float]]] = {}
    cohort_basis_hist: list[dict] = []
    cohort0_cert_preds: dict[str, tuple[np.ndarray, float]] = {}

    for k in range(5):
        t0_c = time.time()
        seed = SEEDS[k]
        train_idx = perm[4000 * k : 4000 * k + 2000]
        test_idx = perm[4000 * k + 2000 : 4000 * k + 4000]

        X_tr = dataset.X_df.iloc[train_idx].reset_index(drop=True)
        y_tr = dataset.y[train_idx]
        sens_tr = X_tr[primary_sens].to_numpy(dtype=int)

        X_te = dataset.X_df.iloc[test_idx].reset_index(drop=True)
        y_te = dataset.y[test_idx]
        sens_te = X_te[primary_sens].to_numpy(dtype=int)
        X_te_flip = _flip_sensitive_df(X_te, dataset.sensitive_cols)

        def _fit_lr(sub):
            sc = StandardScaler()
            Xs = sc.fit_transform(X_tr.iloc[sub].to_numpy(dtype=float))
            clf = LogisticRegression(max_iter=1000, random_state=seed).fit(Xs, y_tr[sub])
            return (lambda df: clf.decision_function(sc.transform(df.to_numpy(dtype=float)))), clf

        def _fit_xgb(sub):
            clf = XGBClassifier(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                eval_metric="logloss",
                random_state=seed,
            ).fit(X_tr.iloc[sub].to_numpy(dtype=float), y_tr[sub])
            return (lambda df: logit(np.clip(clf.predict_proba(df.to_numpy(dtype=float))[:, 1], 1e-4, 1.0 - 1e-4))), clf

        def _fit_lgb(sub, drop_s: bool):
            df_s = _drop_sens(X_tr.iloc[sub], dataset.sensitive_cols) if drop_s else X_tr.iloc[sub]
            clf = LGBMClassifier(
                n_estimators=80,
                max_depth=3,
                num_leaves=7,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                min_child_samples=5,
                verbose=-1,
                random_state=seed,
            ).fit(df_s, y_tr[sub])
            return (
                lambda df: logit(
                    np.clip(clf.predict_proba(_drop_sens(df, dataset.sensitive_cols) if drop_s else df)[:, 1], 1e-4, 1.0 - 1e-4)
                ),
                clf,
            )

        def _fit_cat(sub, drop_s: bool):
            df_s = _drop_sens(X_tr.iloc[sub], dataset.sensitive_cols) if drop_s else X_tr.iloc[sub]
            clf = CatBoostClassifier(
                iterations=120, depth=4, learning_rate=0.05, l2_leaf_reg=5.0, verbose=0, random_seed=seed
            ).fit(df_s, y_tr[sub])
            return (
                lambda df: logit(
                    np.clip(clf.predict_proba(_drop_sens(df, dataset.sensitive_cols) if drop_s else df)[:, 1], 1e-4, 1.0 - 1e-4)
                ),
                clf,
            )

        def _fit_ebm(sub):
            df_s = _drop_sens(X_tr.iloc[sub], dataset.sensitive_cols)
            clf = ExplainableBoostingClassifier(
                interactions=3, max_bins=16, outer_bags=4, learning_rate=0.03, max_rounds=300, n_jobs=1, random_state=seed
            ).fit(df_s, y_tr[sub])
            return (
                lambda df: logit(np.clip(clf.predict_proba(_drop_sens(df, dataset.sensitive_cols))[:, 1], 1e-4, 1.0 - 1e-4)),
                clf,
            )

        def _fit_fairlearn_eg(sub):
            df_s = _drop_sens(X_tr.iloc[sub], dataset.sensitive_cols)
            base_est = LGBMClassifier(
                n_estimators=50, max_depth=3, num_leaves=7, learning_rate=0.05, min_child_samples=5, verbose=-1, random_state=seed
            )
            eg = ExponentiatedGradient(
                estimator=base_est, constraints=DemographicParity(difference_bound=0.10), max_iter=15
            )
            eg.fit(df_s, y_tr[sub], sensitive_features=sens_tr[sub])
            return (
                lambda df: logit(np.clip(eg._pmf_predict(_drop_sens(df, dataset.sensitive_cols))[:, 1], 1e-4, 1.0 - 1e-4)),
                eg,
            )

        basis_mode = _select_acsincome_basis_mode(X_tr, y_tr, dataset, seed)
        cohort_basis_hist.append({"cohort": k, "seed": seed, "basis_mode": basis_mode})

        def _fit_idea_direct_zero(sub):
            X_s = X_tr.iloc[sub].reset_index(drop=True)
            cal = IDEACalibrator(
                mode=basis_mode,
                **_idea_priors_for_n(len(X_s)),
                em_iters=10,
                monotonic_signs={},
                enforce_verbal_spacing=False,
            )
            cal.fit(
                X_s, None, dataset.binary_cols, dataset.continuous_cols, y_true=y_tr[sub], label_weight=1.0
            )
            mod = direct_zero_intervention(cal, dataset.sensitive_cols)
            return mod.predict_logits, mod

        def _fit_idea_aligned_fair(sub):
            X_s = X_tr.iloc[sub].reset_index(drop=True)
            y_s = y_tr[sub]
            sens_s = sens_tr[sub]
            skf_in = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + len(sub))
            oof_s1 = np.zeros(len(X_s), dtype=float)
            for j_tr, j_va in skf_in.split(X_s, y_s):
                X_j = X_s.iloc[j_tr].reset_index(drop=True)
                cal_j = IDEACalibrator(
                    mode=basis_mode,
                    **_idea_priors_for_n(len(X_j)),
                    em_iters=10,
                    monotonic_signs={},
                    enforce_verbal_spacing=False,
                )
                cal_j.fit(
                    X_j, None, dataset.binary_cols, dataset.continuous_cols, y_true=y_s[j_tr], label_weight=1.0
                )
                mod_j = direct_zero_intervention(cal_j, dataset.sensitive_cols)
                oof_s1[j_va] = mod_j.predict_logits(X_s.iloc[j_va].reset_index(drop=True))
            ca_s, cb_s = fit_global_monotonic_calibration(oof_s1, y_s)
            t_s, _ = select_shared_threshold(
                sigmoid(ca_s * oof_s1 + cb_s), y_s, sens_s, max_dpd=0.22, use_exact_cutpoints=True
            )
            c0_s = (float(logit(np.clip(t_s, 1e-6, 1.0 - 1e-6))) - cb_s) / max(ca_s, 1e-8)

            cal_full = IDEACalibrator(
                mode=basis_mode,
                **_idea_priors_for_n(len(X_s)),
                em_iters=10,
                monotonic_signs={},
                enforce_verbal_spacing=False,
            )
            cal_full.fit(
                X_s, None, dataset.binary_cols, dataset.continuous_cols, y_true=y_s, label_weight=1.0
            )
            mod_af = aligned_fairness_debias_intervention(
                cal_full,
                X_s,
                dataset.sensitive_cols,
                X_cov_df=X_s,
                decision_logit_boundary=c0_s,
                cal_a=ca_s,
                cal_b=cb_s,
                eps_dpd=0.08,
                eps_corr=0.08,
            )
            return mod_af.predict_logits, mod_af

        model_specs = [
            ("LogisticRegression (+Cal/t*)", _fit_lr, False),
            ("XGBoost (+Cal/t*)", _fit_xgb, False),
            ("LightGBM (+Cal/t*)", lambda sub: _fit_lgb(sub, False), False),
            ("LightGBM-CF0 (Drop-S +Cal/t*)", lambda sub: _fit_lgb(sub, True), True),
            ("CatBoost (+Cal/t*)", lambda sub: _fit_cat(sub, False), False),
            ("CatBoost-CF0 (Drop-S +Cal/t*)", lambda sub: _fit_cat(sub, True), True),
            ("EBM-CF0 (Glass-Box SOTA, Drop-S +Cal/t*)", _fit_ebm, True),
            ("Fairlearn-EG (LightGBM, DP<=0.10, CF=0)", _fit_fairlearn_eg, True),
            ("TabPFN-v2 (+Cal/t*)", lambda sub: _fit_tabpfn_logits(X_tr.iloc[sub], y_tr[sub], dataset.sensitive_cols, ckpt_path, False), False),
            ("TabPFN-v2-CF0 (Drop-S +Cal/t*)", lambda sub: _fit_tabpfn_logits(X_tr.iloc[sub], y_tr[sub], dataset.sensitive_cols, ckpt_path, True), True),
            ("HiRisk-IDEA-FARD v2 (Direct-Zero, Glass-Box CF=0)", _fit_idea_direct_zero, True),
            ("HiRisk-IDEA-FARD v2 (Aligned-Fair, Glass-Box CF=0)", _fit_idea_aligned_fair, True),
        ]

        fard_names = {
            "HiRisk-IDEA-FARD v2 (Direct-Zero, Glass-Box CF=0)",
            "HiRisk-IDEA-FARD v2 (Aligned-Fair, Glass-Box CF=0)",
        }
        cert_targets = (
            {"EBM-CF0 (Glass-Box SOTA, Drop-S +Cal/t*)", *fard_names}
            if existing_acs is not None
            else {
                "EBM-CF0 (Glass-Box SOTA, Drop-S +Cal/t*)",
                "TabPFN-v2-CF0 (Drop-S +Cal/t*)",
                *fard_names,
            }
        )

        for mname, fn, is_cf0 in model_specs:
            if existing_acs is not None:
                if mname not in fard_names and not (k == 0 and mname in cert_targets):
                    continue
            tm0 = time.time()
            # Evaluate normally via equal calibration/t* budget AND capture cert predictions cleanly for cohort 0
            if k == 0 and mname in cert_targets:
                skf_o = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
                oof_z = np.zeros(len(X_tr), dtype=float)
                for in_tr, in_va in skf_o.split(X_tr, y_tr):
                    pf, _ = fn(in_tr)
                    oof_z[in_va] = pf(X_tr.iloc[in_va].reset_index(drop=True))
                ca, cb = fit_global_monotonic_calibration(oof_z, y_tr)
                t_st, dpd_hit = select_shared_threshold(
                    sigmoid(ca * oof_z + cb), y_tr, sens_tr, max_dpd=0.22, use_exact_cutpoints=True
                )
                pf_full, m_obj = fn(np.arange(len(X_tr)))
                z_te = pf_full(X_te)
                z_flip = pf_full(X_te_flip)
                assert np.allclose(z_te, z_flip, atol=1e-12), f"{mname} violated CF=0!"
                p_te = np.asarray(sigmoid(ca * z_te + cb), dtype=float)
                m_res = compute_all_metrics(y_te, p_te, sens_te, threshold=t_st)
                m_res["aurc"] = compute_aurc(y_te, p_te, threshold=t_st)
                m_res["dpd_constraint_hit"] = float(dpd_hit)
                m_res["cf_max_diff"] = 0.0
                m_res["threshold"] = float(t_st)
                p_cert = np.asarray(sigmoid(ca * pf_full(X_cert) + cb), dtype=float)
                cohort0_cert_preds[mname] = (p_cert, float(t_st))
                del m_obj
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if existing_acs is not None and mname not in fard_names:
                    print(f"  [cohort {k}] {mname} (cert-only) done in {time.time() - tm0:.1f}s")
                    continue
            else:
                m_res, _, t_st = _eval_and_assert_external(
                    mname, fn, X_tr, y_tr, sens_tr, X_te, y_te, sens_te, X_te_flip, seed, is_cf0=is_cf0
                )
                m_res["threshold"] = float(t_st)
            per_cohort.setdefault(mname, []).append(m_res)
            print(f"  [cohort {k}] {mname} done in {time.time() - tm0:.1f}s")

        print(f"[Part 2: ACSIncome cohort {k}/4] basis={basis_mode} done in {time.time() - t0_c:.1f}s")

    if existing_acs is not None:
        agg_models = {
            mname: (_agg_metrics(per_cohort[mname]) if mname in per_cohort else mstats)
            for mname, mstats in existing_acs["models_5cohort"].items()
        }
    else:
        agg_models = {k: _agg_metrics(v) for k, v in per_cohort.items()}

    dz_key = "HiRisk-IDEA-FARD v2 (Direct-Zero, Glass-Box CF=0)"
    af_key = "HiRisk-IDEA-FARD v2 (Aligned-Fair, Glass-Box CF=0)"
    cmp_baselines = [
        "TabPFN-v2-CF0 (Drop-S +Cal/t*)",
        "TabPFN-v2 (+Cal/t*)",
        "EBM-CF0 (Glass-Box SOTA, Drop-S +Cal/t*)",
        "Fairlearn-EG (LightGBM, DP<=0.10, CF=0)",
        "LightGBM-CF0 (Drop-S +Cal/t*)",
        "CatBoost-CF0 (Drop-S +Cal/t*)",
    ]
    paired_tests: dict[str, dict] = {}
    for focus_name, fkey in [("direct_zero", dz_key), ("aligned_fair", af_key)]:
        paired_tests[focus_name] = {}
        for bkey in cmp_baselines:
            paired_tests[focus_name][bkey] = {
                mk: _paired_stats(agg_models[fkey][mk]["values"], agg_models[bkey][mk]["values"], lower_is_better=lb)
                for mk, lb in [("aurc", True), ("auroc", False), ("dpd", True), ("eod", True)]
            }

    # Disjoint n_cert=3000 finite-sample Maurer-Pontil Empirical-Bernstein certification (Cohort 0 models)
    eb_certs = []
    eb_pairs = [
        ("FARD v2 (Aligned-Fair) - FARD v2 (Direct-Zero)", af_key, dz_key),
        ("FARD v2 (Direct-Zero) - EBM-CF0", dz_key, "EBM-CF0 (Glass-Box SOTA, Drop-S +Cal/t*)"),
        ("FARD v2 (Aligned-Fair) - EBM-CF0", af_key, "EBM-CF0 (Glass-Box SOTA, Drop-S +Cal/t*)"),
        ("FARD v2 (Direct-Zero) - TabPFN-v2-CF0", dz_key, "TabPFN-v2-CF0 (Drop-S +Cal/t*)"),
        ("FARD v2 (Aligned-Fair) - TabPFN-v2-CF0", af_key, "TabPFN-v2-CF0 (Drop-S +Cal/t*)"),
    ]
    for pname, ka, kb in eb_pairs:
        if ka not in cohort0_cert_preds or kb not in cohort0_cert_preds:
            continue
        pa, ta = cohort0_cert_preds[ka]
        pb, tb = cohort0_cert_preds[kb]
        eb_certs.append(_eb_pair_summary(pname, y_cert, pa, ta, pb, tb, delta=0.05))

    print(f"[Part 2: ACSIncome] All 5 disjoint cohorts + n_cert=3000 EB done in {time.time() - t0_all:.1f}s")
    return {
        "domain": "Income (CA 2018)",
        "dataset": "acs_income",
        "n_per_cohort_train": 2000,
        "n_per_cohort_test": 2000,
        "n_cert_eb": 3000,
        "cohort_basis_hist": cohort_basis_hist,
        "models_5cohort": agg_models,
        "paired_tests": paired_tests,
        "eb_certificates_n3000": eb_certs,
    }


def _plot_fig9(part1_domains: list[dict], part2_acs: dict, out_path: Path) -> None:
    """Plot publication-grade Figure 9: Left=3-Domain AURC w/ TabPFN-v2, Right=ACSIncome DPD vs AURC."""
    plt.rcParams.update(
        {
            "font.size": 8.6,
            "axes.titlesize": 9.6,
            "axes.labelsize": 8.6,
            "legend.fontsize": 7.4,
            "figure.dpi": 200,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # Left panel: 3-domain AURC comparison including TabPFN-v2 & TabPFN-v2-CF0
    ax_l = axes[0]
    dom_names = [d["domain"] for d in part1_domains]
    bar_models = [
        ("TabPFN-v2 (+Cal/t*)", "TabPFN-v2 (CF>0)", "#8da0cb"),
        ("TabPFN-v2-CF0 (Drop-S +Cal/t*)", "TabPFN-v2-CF0", "#66c2a5"),
        ("EBM-CF0 (Glass-Box SOTA, Drop-S +Cal/t*)", "EBM-CF0", "#4daf4a"),
        ("Fairlearn-EG (LightGBM, DP<=0.10, CF=0)", "Fairlearn-EG", "#ff7f00"),
        ("HiRisk-IDEA-FARD v2 (GAM + EB-Shrink, Std Conf)", "FARD v2 (CF=0)", "#e41a1c"),
    ]
    x = np.arange(len(dom_names))
    w = 0.155
    for idx, (mkey, lbl, col) in enumerate(bar_models):
        offset = (idx - (len(bar_models) - 1) / 2.0) * w
        means = [d["models_5seed"][mkey]["aurc"]["mean"] for d in part1_domains]
        stds = [d["models_5seed"][mkey]["aurc"]["std"] for d in part1_domains]
        bars = ax_l.bar(
            x + offset, means, width=w * 0.92, yerr=stds, capsize=2.5, color=col, edgecolor="#222222", linewidth=0.5, label=lbl, alpha=0.92
        )
        for b, val, err in zip(bars, means, stds):
            ax_l.text(
                b.get_x() + b.get_width() / 2.0,
                val + err + 0.008,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=6.2,
                rotation=90,
            )

    ax_l.set_xticks(x)
    ax_l.set_xticklabels([f"{d['domain']}\n({d['dataset']})" for d in part1_domains])
    ax_l.set_ylabel("Selective Risk (AURC ↓)")
    ax_l.set_title("Small/Medium Benchmarks: TabPFN-v2 vs. FARD v2 (5 Seeds)")
    ax_l.set_ylim(0.0, 0.47)
    ax_l.grid(axis="y", alpha=0.28)
    ax_l.legend(loc="upper left", ncol=2, frameon=True)

    # Right panel: Large-scale ACSIncome (5 disjoint cohorts) DPD vs AURC
    ax_r = axes[1]
    acs_m = part2_acs["models_5cohort"]
    pts = [
        ("LogisticRegression (+Cal/t*)", "LR (CF>0)", "#999999", "x"),
        ("LightGBM (+Cal/t*)", "LGBM (CF>0)", "#a65628", "^"),
        ("CatBoost (+Cal/t*)", "CatBoost (CF>0)", "#b2df8a", "v"),
        ("TabPFN-v2 (+Cal/t*)", "TabPFN-v2 (CF>0)", "#8da0cb", "P"),
        ("TabPFN-v2-CF0 (Drop-S +Cal/t*)", "TabPFN-v2-CF0", "#1b9e77", "s"),
        ("EBM-CF0 (Glass-Box SOTA, Drop-S +Cal/t*)", "EBM-CF0", "#377eb8", "s"),
        ("Fairlearn-EG (LightGBM, DP<=0.10, CF=0)", "Fairlearn-EG", "#ff7f00", "D"),
        ("HiRisk-IDEA-FARD v2 (Direct-Zero, Glass-Box CF=0)", "FARD v2 (Direct-Zero)", "#984ea3", "^"),
        ("HiRisk-IDEA-FARD v2 (Aligned-Fair, Glass-Box CF=0)", "FARD v2 (Aligned-Fair)", "#e41a1c", "*"),
    ]
    offsets_r = {
        "LR (CF>0)": (-10, 7),
        "LGBM (CF>0)": (-20, 7),
        "CatBoost (CF>0)": (6, 7),
        "TabPFN-v2 (CF>0)": (-26, -13),
        "TabPFN-v2-CF0": (-42, -13),
        "EBM-CF0": (7, -6),
        "Fairlearn-EG": (8, -3),
        "FARD v2 (Direct-Zero)": (-24, 13),
        "FARD v2 (Aligned-Fair)": (9, 3),
    }
    ax_r.axvspan(0.0, 0.15, color="#e6f5c9", alpha=0.35, label="Fair Zone (DPD≤0.15)")
    ax_r.axvline(0.15, color="#66a61e", linestyle="--", linewidth=1.0, alpha=0.8)

    y_vals = []
    x_vals = []
    for mkey, short_lbl, col, mk in pts:
        st = acs_m[mkey]
        dpd = st["dpd"]["mean"]
        aurc = st["aurc"]["mean"]
        x_vals.append(dpd)
        y_vals.append(aurc)
        msize = 12 if mk == "*" else 7
        ax_r.plot(
            dpd, aurc, marker=mk, markersize=msize, linestyle="None", color=col,
            markeredgecolor="#222222", markeredgewidth=0.7, label=short_lbl,
        )
        dx, dy = offsets_r.get(short_lbl, (5, 4))
        ax_r.annotate(short_lbl, (dpd, aurc), xytext=(dx, dy), textcoords="offset points", fontsize=7.0, color="#222222")

    yspan = max(y_vals) - min(y_vals)
    xspan = max(x_vals) - min(x_vals)
    ax_r.set_xlim(max(-0.005, min(x_vals) - 0.16 * xspan), max(x_vals) + 0.22 * xspan)
    ax_r.set_ylim(min(y_vals) - 0.15 * yspan, max(y_vals) + 0.16 * yspan)
    ax_r.set_xlabel("Demographic Parity Difference on Sex (DPD ↓)")
    ax_r.set_ylabel("Selective Risk (AURC ↓)")
    ax_r.set_title("Folktables ACSIncome (5 Disjoint Cohorts, N=20,000): Fairness vs. AURC")
    ax_r.grid(alpha=0.28)
    ax_r.legend(loc="upper right", ncol=2, fontsize=6.6, frameon=True)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _write_markdown(payload: dict, out_md: Path) -> None:
    lines = [
        "# External SOTA v3 Benchmark: TabPFN v2 + Disjoint Folktables ACSIncome (Zero New LLM API Calls)",
        "",
        f"Verified `cache_entries = {payload['cache_entries']}` (zero new LLM queries).",
        "",
        "## 1. Existing 3 Domains: TabPFN-v2 & TabPFN-v2-CF0 vs. EBM-CF0, Fairlearn-EG & FARD v2",
        "",
        "| Domain | Model | CF Max Δp | Acc ↑ | Macro-F1 ↑ | AUROC ↑ | ECE ↓ | DPD ↓ | EOD ↓ | AURC ↓ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    focus_order = [
        "EBM-CF0 (Glass-Box SOTA, Drop-S +Cal/t*)",
        "Fairlearn-EG (LightGBM, DP<=0.10, CF=0)",
        "TabPFN-v2 (+Cal/t*)",
        "TabPFN-v2-CF0 (Drop-S +Cal/t*)",
        "HiRisk-IDEA v3 (Adaptive + Aligned-Fair)",
        "HiRisk-IDEA-FARD v1",
        "HiRisk-IDEA-FARD v2 (GAM + EB-Shrink, Std Conf)",
    ]
    for dom in payload["part1_small_domains"]:
        for mname in focus_order:
            st = dom["models_5seed"][mname]
            lines.append(
                f"| {dom['domain']} (`{dom['dataset']}`) | {mname} | {st['cf_max_diff']['mean']:.4f} | "
                f"{st['accuracy']['mean']:.3f}±{st['accuracy']['std']:.3f} | "
                f"{st['macro_f1']['mean']:.3f}±{st['macro_f1']['std']:.3f} | "
                f"{st['auroc']['mean']:.3f}±{st['auroc']['std']:.3f} | "
                f"{st['ece']['mean']:.3f}±{st['ece']['std']:.3f} | "
                f"{st['dpd']['mean']:.3f}±{st['dpd']['std']:.3f} | "
                f"{st['eod']['mean']:.3f}±{st['eod']['std']:.3f} | "
                f"{st['aurc']['mean']:.3f}±{st['aurc']['std']:.3f} |"
            )

    lines.extend(
        [
            "",
            "## 2. Part 1 Paired Tests: FARD v2 (Std Conf) vs. TabPFN-v2 / TabPFN-v2-CF0",
            "",
            "| Domain | Baseline | AURC Δ (FARDv2−Base) | AURC Wins | p_ttest / p_perm(2s/1s) | AUROC Δ | p_ttest | DPD Δ | EOD Δ |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for dom in payload["part1_small_domains"]:
        for tkey in ("TabPFN-v2 (+Cal/t*)", "TabPFN-v2-CF0 (Drop-S +Cal/t*)"):
            md = dom["paired_vs_fard_v2"][tkey]
            sa, su, sd, se = md["aurc"], md["auroc"], md["dpd"], md["eod"]
            lines.append(
                f"| {dom['domain']} | {tkey} | {sa['mean_diff']:+.5f} | {sa['wins']}/{sa['ties']}/{sa['losses']} | "
                f"{sa['p_ttest']:.4f} / {sa['p_perm_two_sided']:.4f} / {sa['p_perm_one_sided']:.4f} | "
                f"{su['mean_diff']:+.5f} | {su['p_ttest']:.4f} | {sd['mean_diff']:+.5f} | {se['mean_diff']:+.5f} |"
            )

    acs = payload["part2_acsincome"]
    lines.extend(
        [
            "",
            "## 3. Large-Scale Folktables ACSIncome (5 Disjoint Cohorts: N_tr=2,000, N_te=2,000 each = 20,000 individuals)",
            "",
            f"OOF-selected FARD v2 basis across cohorts: `{acs['cohort_basis_hist']}`",
            "",
            "| Model | CF Max Δp | Acc ↑ | Macro-F1 ↑ | AUROC ↑ | ECE ↓ | DPD ↓ | EOD ↓ | AURC ↓ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for mname, st in acs["models_5cohort"].items():
        lines.append(
            f"| {mname} | {st['cf_max_diff']['mean']:.4f} | "
            f"{st['accuracy']['mean']:.3f}±{st['accuracy']['std']:.3f} | "
            f"{st['macro_f1']['mean']:.3f}±{st['macro_f1']['std']:.3f} | "
            f"{st['auroc']['mean']:.3f}±{st['auroc']['std']:.3f} | "
            f"{st['ece']['mean']:.3f}±{st['ece']['std']:.3f} | "
            f"{st['dpd']['mean']:.3f}±{st['dpd']['std']:.3f} | "
            f"{st['eod']['mean']:.3f}±{st['eod']['std']:.3f} | "
            f"{st['aurc']['mean']:.3f}±{st['aurc']['std']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 4. ACSIncome 5-Disjoint-Cohort Paired Tests (Direct-Zero & Aligned-Fair vs. SOTA Baselines)",
            "",
            "| FARD Variant | Baseline | AURC Δ | AURC Wins | p_ttest (AURC) | AUROC Δ | p_ttest (AUROC) | DPD Δ | p_ttest (DPD) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for arm, bdict in acs["paired_tests"].items():
        for bname, md in bdict.items():
            sa, su, sd = md["aurc"], md["auroc"], md["dpd"]
            lines.append(
                f"| {arm} | {bname} | {sa['mean_diff']:+.5f} | {sa['wins']}/{sa['ties']}/{sa['losses']} | "
                f"{sa['p_ttest']:.4f} | {su['mean_diff']:+.5f} | {su['p_ttest']:.4f} | {sd['mean_diff']:+.5f} | {sd['p_ttest']:.4f} |"
            )

    lines.extend(
        [
            "",
            "## 5. Real-Data Disjoint Certification Split (n_cert=3,000) Maurer-Pontil EB Bounds (delta=0.05)",
            "",
            "| Comparison Pair | Brier Diff | EB Var(Brier) | EB Radius(Brier) | EB UCB(Brier) | 0-1 Diff | EB Radius(0-1) | EB UCB(0-1) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for eb in acs["eb_certificates_n3000"]:
        lines.append(
            f"| {eb['pair']} | {eb['mean_brier_diff']:+.5f} | {eb['var_brier_diff']:.5f} | "
            f"{eb['eb_radius_brier']:.5f} | {eb['eb_ucb_brier']:+.5f} | "
            f"{eb['mean_err01_diff']:+.5f} | {eb['eb_radius_01']:.5f} | {eb['eb_ucb_01']:+.5f} |"
        )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="External SOTA v3 Benchmark: TabPFN v2 + ACSIncome")
    parser.add_argument(
        "--refresh-acs-fard-only",
        action="store_true",
        help="Reuse existing Part 1 and 10 external ACSIncome baselines from sota_benchmark_v3.json.",
    )
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=UserWarning)
    out_dir = Path(OUTPUT_DIR)
    v2_json_path = out_dir / "sota_benchmark_v2.json"
    out_json = out_dir / "sota_benchmark_v3.json"
    out_md = out_dir / "sota_benchmark_v3.md"
    out_fig = out_dir / "fig9_tabpfn_and_acsincome.png"
    ms_fig = Path(__file__).resolve().parents[2] / "manuscript" / "figures" / "fig9_tabpfn_and_acsincome.png"

    client = CachedLLMClient()
    cache_before = client.cache_count()
    assert cache_before == 1459, f"Expected cache_entries=1459 before run, got {cache_before}"

    ckpt_path = _resolve_tabpfn_checkpoint()
    print(f"Resolved TabPFN v2 checkpoint: {ckpt_path}")

    if args.refresh_acs_fard_only and out_json.exists():
        prev = json.loads(out_json.read_text(encoding="utf-8"))
        part1_domains = prev["part1_small_domains"]
        part2_acs = run_part2_acsincome(ckpt_path, existing_acs=prev["part2_acsincome"])
    else:
        part1_domains = run_part1_small_domains_tabpfn(client, v2_json_path, ckpt_path)
        part2_acs = run_part2_acsincome(ckpt_path)

    cache_after = client.cache_count()
    client.close()
    assert cache_after == 1459, f"Cache count mutated from 1459 to {cache_after}!"

    payload = {
        "cache_entries": int(cache_after),
        "part1_small_domains": part1_domains,
        "part2_acsincome": part2_acs,
    }

    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_markdown(payload, out_md)
    _plot_fig9(part1_domains, part2_acs, out_fig)
    _plot_fig9(part1_domains, part2_acs, ms_fig)

    print(f"cache_entries={cache_after} (zero new API calls!)")
    print(f"Saved JSON: {out_json}")
    print(f"Saved MD: {out_md}")
    print(f"Saved Figure: {out_fig} and {ms_fig}")


if __name__ == "__main__":
    main()
