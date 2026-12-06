"""Zero-API External SOTA v4 Benchmark: FARD v3 (GAM-Sparse, Threshold-Aligned Ranking, Unified Stage-2, 10 Seeds & 10 Disjoint Cohorts)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
import warnings

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import matplotlib.pyplot as plt
import numpy as np
from catboost import CatBoostClassifier
from fairlearn.reductions import DemographicParity, ExponentiatedGradient
from interpret.glassbox import ExplainableBoostingClassifier
from lightgbm import LGBMClassifier
from scipy.special import expit as sigmoid
from scipy.special import logit
from sklearn.model_selection import StratifiedKFold, train_test_split

from hirisk_idea.config import OUTPUT_DIR
from hirisk_idea.core import (
    IDEACalibrator,
    aligned_fairness_debias_intervention,
    compute_aurc,
    compute_laplace_fisher_variance,
    compute_threshold_aligned_confidence,
    direct_zero_intervention,
    empirical_bernstein_ucb,
    estimate_teacher_oof_variance,
    fit_error_prob_confidence_oof,
    fit_global_monotonic_calibration,
    predict_error_prob_confidence,
    sample_wise_fisher_weights,
    select_risk_controlled_gamma,
    select_shared_threshold,
)
from hirisk_idea.data import load_acs_income
from hirisk_idea.eval import compute_all_metrics
from hirisk_idea.eval.fard_ablation_and_stats import (
    _agg_metrics,
    _paired_stats,
    _reconstruct_domain_cache_pools,
)
from hirisk_idea.eval.sota_benchmark_v2 import _select_fard_v2_basis_mode
from hirisk_idea.llm import CachedLLMClient
from hirisk_idea.run_journal_experiments import DOMAIN_CONFIGS

SEEDS_10: list[int] = list(range(42, 52))


def _drop_sens(df, sensitive_cols: list[str]):
    drop_cols = [c for c in sensitive_cols if c in df.columns]
    return df.drop(columns=drop_cols) if drop_cols else df


def _flip_sensitive_df(df, sensitive_cols: list[str]):
    out = df.copy()
    for scol in sensitive_cols:
        if scol in out.columns:
            out[scol] = 1.0 - out[scol].astype(float)
    return out


def _measure_max_cf_diff(
    pred_fn,
    base_vals: np.ndarray,
    X_df,
    sensitive_cols: list[str],
) -> float:
    """Measure exact max |f(X) - f(X_flip)| across joint and single-attribute sensitive flips."""
    max_diff = 0.0
    flips = [_flip_sensitive_df(X_df, sensitive_cols)]
    if len(sensitive_cols) > 1:
        for scol in sensitive_cols:
            flips.append(_flip_sensitive_df(X_df, [scol]))
    for X_f in flips:
        vals_f = np.asarray(pred_fn(X_f), dtype=float)
        diff = float(np.max(np.abs(base_vals - vals_f))) if len(base_vals) > 0 else 0.0
        if diff > max_diff:
            max_diff = diff
    return max_diff


def _eval_cf0_external_with_tstar(
    name: str,
    fit_fn,
    X_tr,
    y_tr: np.ndarray,
    sens_tr: np.ndarray,
    X_te,
    y_te: np.ndarray,
    sens_te: np.ndarray,
    X_te_flip,
    sensitive_cols: list[str],
    seed: int,
    max_dpd: float = 0.22,
    X_cert=None,
) -> tuple[dict[str, float], np.ndarray | None, float]:
    """Equal-budget OOF Platt + exact-cutpoint t* evaluation reporting both aurc_std and aurc_tstar."""
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof_logits = np.zeros(len(X_tr), dtype=float)
    for in_tr, in_va in skf.split(X_tr, y_tr):
        pred_fn, _ = fit_fn(in_tr)
        oof_logits[in_va] = pred_fn(X_tr.iloc[in_va].reset_index(drop=True))

    cal_a, cal_b = fit_global_monotonic_calibration(oof_logits, y_tr)
    oof_probs = sigmoid(cal_a * oof_logits + cal_b)
    t_star, dpd_hit = select_shared_threshold(
        oof_probs, y_tr, sens_tr, max_dpd=max_dpd, use_exact_cutpoints=True
    )

    pred_fn_full, _ = fit_fn(np.arange(len(X_tr)))
    z_te = np.asarray(pred_fn_full(X_te), dtype=float)
    z_cf_diff = _measure_max_cf_diff(pred_fn_full, z_te, X_te, sensitive_cols)
    assert z_cf_diff < 1e-12, f"{name} violated CF=0 (max_diff={z_cf_diff})!"

    p_te = np.asarray(sigmoid(cal_a * z_te + cal_b), dtype=float)
    p_cf_diff = _measure_max_cf_diff(
        lambda df: sigmoid(cal_a * np.asarray(pred_fn_full(df), dtype=float) + cal_b),
        p_te,
        X_te,
        sensitive_cols,
    )
    assert p_cf_diff < 1e-12, f"{name} violated CF=0 on probabilities (max_diff={p_cf_diff})!"

    m = compute_all_metrics(y_te, p_te, sens_te, threshold=t_star)
    m["aurc_std"] = compute_aurc(y_te, p_te, threshold=t_star)
    m["aurc_tstar"] = compute_aurc(
        y_te,
        p_te,
        threshold=t_star,
        confidence_scores=compute_threshold_aligned_confidence(p_te, t_star),
    )
    m["aurc"] = m["aurc_tstar"]
    m["dpd_constraint_hit"] = 1.0 if dpd_hit else 0.0
    m["threshold"] = float(t_star)
    m["cf_max_diff"] = float(p_cf_diff)

    p_cert = (
        np.asarray(sigmoid(cal_a * pred_fn_full(X_cert) + cal_b), dtype=float)
        if X_cert is not None
        else None
    )
    return m, p_cert, float(t_star)


def _idea_kwargs_for_option(
    opt: str,
    n_obs: int,
    sensitive_cols: list[str],
    monotonic_signs: dict[str, int],
    large_sample: bool,
    label_smoothing: float,
) -> dict:
    """Map basis candidate name to clean IDEACalibrator hyperparameters."""
    if large_sample:
        n = float(max(1, n_obs))
        l2_m, l2_h, l2_i, l1_i = 5.0 / n, 10.0 / n, 10.0 / n, 1.0 / n
    else:
        l2_m, l2_h, l2_i, l1_i = 0.05, 0.35, 0.30, 0.01

    if opt in ("linear", "additive_hinge_v2"):
        return {
            "mode": "additive_hinge" if opt == "additive_hinge_v2" else "linear",
            "l2_main": l2_m,
            "l2_hinge": 0.80 if opt == "additive_hinge_v2" else l2_h,
            "l2_inter": l2_i,
            "l1_inter": l1_i,
            "max_interactions": 0,
            "exclude_interaction_cols": sensitive_cols,
            "em_iters": 10,
            "monotonic_signs": monotonic_signs,
            "enforce_verbal_spacing": False,
            "label_smoothing": label_smoothing,
        }
    kmax = 0 if opt == "gam_sparse_k0" else (6 if large_sample else 4)
    return {
        "mode": "gam_sparse",
        "l2_main": l2_m,
        "l2_hinge": l2_h,
        "l2_inter": l2_i,
        "l1_inter": l1_i,
        "max_interactions": kmax,
        "exclude_interaction_cols": sensitive_cols,
        "em_iters": 10,
        "monotonic_signs": monotonic_signs,
        "enforce_verbal_spacing": False,
        "label_smoothing": label_smoothing,
    }


def _select_v3_basis_oof(
    X_tr,
    y_tr: np.ndarray,
    dataset,
    monotonic_signs: dict[str, int],
    seed: int,
    large_sample: bool,
    label_smoothing: float,
) -> str:
    """Select strictly inside X_tr among linear, gam_sparse_k0, and gam_sparse_k4/6 via OOF Brier."""
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    cands = ("linear", "gam_sparse_k0", "gam_sparse_k6" if large_sample else "gam_sparse_k4")
    brier_by_opt: dict[str, float] = {}
    for opt in cands:
        oof_z = np.zeros(len(X_tr), dtype=float)
        for in_tr, in_va in skf.split(X_tr, y_tr):
            X_s = X_tr.iloc[in_tr].reset_index(drop=True)
            kw = _idea_kwargs_for_option(
                opt, len(X_s), dataset.sensitive_cols, monotonic_signs, large_sample, label_smoothing
            )
            cal = IDEACalibrator(**kw)
            cal.fit(
                X_s, None, dataset.binary_cols, dataset.continuous_cols, y_true=y_tr[in_tr], label_weight=1.0
            )
            mod = direct_zero_intervention(cal, dataset.sensitive_cols)
            oof_z[in_va] = mod.predict_logits(X_tr.iloc[in_va].reset_index(drop=True))
        ca, cb = fit_global_monotonic_calibration(oof_z, y_tr)
        oof_p = sigmoid(ca * oof_z + cb)
        brier_by_opt[opt] = float(np.mean((y_tr.astype(float) - oof_p) ** 2))

    best_opt = "linear"
    best_brier = brier_by_opt["linear"]
    for opt in cands[1:]:
        if brier_by_opt[opt] < best_brier - 1e-4:
            best_brier = brier_by_opt[opt]
            best_opt = opt
    return best_opt


def _fit_fard_v3_stage1(
    X_sub,
    y_sub: np.ndarray,
    v_sub: np.ndarray | None,
    dataset,
    monotonic_signs: dict[str, int],
    basis_opt: str,
    gamma: float,
    seed_local: int,
    large_sample: bool,
    label_smoothing: float,
    prior_n0: float = 20.0,
    prior_sigma_sq: float = 1.5,
) -> IDEACalibrator:
    kw = _idea_kwargs_for_option(
        basis_opt, len(X_sub), dataset.sensitive_cols, monotonic_signs, large_sample, label_smoothing
    )
    cal0 = IDEACalibrator(**kw)
    cal0.fit(X_sub, None, dataset.binary_cols, dataset.continuous_cols, y_true=y_sub, label_weight=1.0)
    mod0 = direct_zero_intervention(cal0, dataset.sensitive_cols)
    if gamma <= 0.0 or v_sub is None:
        return mod0

    sigma_llm_sq = estimate_teacher_oof_variance(
        v_sub, y_sub, seed=seed_local, prior_n0=prior_n0, prior_sigma_sq=prior_sigma_sq
    )
    v_stu = compute_laplace_fisher_variance(mod0, X_sub, X_sub, dataset.sensitive_cols)
    w_i = sample_wise_fisher_weights(v_stu, sigma_llm_sq, gamma)
    cal_f = IDEACalibrator(**kw)
    cal_f.fit(X_sub, v_sub, dataset.binary_cols, dataset.continuous_cols, y_true=y_sub, label_weight=(1.0 - w_i))
    return direct_zero_intervention(cal_f, dataset.sensitive_cols)


def _run_fard_v3_unified(
    X_tr,
    y_tr: np.ndarray,
    v_tr: np.ndarray | None,
    sens_tr: np.ndarray,
    X_te,
    y_te: np.ndarray,
    sens_te: np.ndarray,
    dataset,
    monotonic_signs: dict[str, int],
    seed: int,
    large_sample: bool,
    label_smoothing: float,
    target_oof_dpd: float,
    eps_dpd: float,
    eps_corr: float,
    basis_opt: str | None = None,
    force_stage2: str | None = None,
    X_cert=None,
) -> tuple[dict[str, float], dict[str, float], dict, tuple[np.ndarray, float] | None, tuple[np.ndarray, float] | None]:
    """Run FARD v3 Stage-1 + Unified Stage-2 (Direct-Zero vs Aligned-Fair OOF selector) + ErrProb ranker."""
    chosen_opt = basis_opt or _select_v3_basis_oof(
        X_tr, y_tr, dataset, monotonic_signs, seed, large_sample, label_smoothing
    )
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)

    # 1. Stage-1 FARD Risk Gate (or pure gamma=0 if no LLM verbal labels)
    if v_tr is not None:
        gammas = (0.0, 0.5, 1.0, 2.0, 4.0)
        oof_logits_by_g = {g: np.zeros(len(X_tr), dtype=float) for g in gammas}
        for in_tr, in_va in skf.split(X_tr, y_tr):
            X_s = X_tr.iloc[in_tr].reset_index(drop=True)
            X_v = X_tr.iloc[in_va].reset_index(drop=True)
            for g in gammas:
                mg = _fit_fard_v3_stage1(
                    X_s, y_tr[in_tr], v_tr[in_tr], dataset, monotonic_signs, chosen_opt, g, seed, large_sample, label_smoothing
                )
                oof_logits_by_g[g][in_va] = mg.predict_logits(X_v)
        oof_brier_by_g = {}
        for g in gammas:
            ca_g, cb_g = fit_global_monotonic_calibration(oof_logits_by_g[g], y_tr)
            p_g = sigmoid(ca_g * oof_logits_by_g[g] + cb_g)
            oof_brier_by_g[g] = (y_tr.astype(float) - p_g) ** 2
        best_gamma, fard_diag = select_risk_controlled_gamma(oof_brier_by_g, delta=0.10, tau_risk=0.003, use_eb=False)
    else:
        best_gamma = 0.0
        fard_diag = {"selected_gamma": 0.0, "selected_is_certified": 0.0}

    # 2. Candidate A: Direct-Zero Stage-2 OOF
    oof_z_dz = np.zeros(len(X_tr), dtype=float)
    oof_v_dz = np.zeros(len(X_tr), dtype=float)
    for in_tr, in_va in skf.split(X_tr, y_tr):
        X_s = X_tr.iloc[in_tr].reset_index(drop=True)
        X_v = X_tr.iloc[in_va].reset_index(drop=True)
        m_dz_f = _fit_fard_v3_stage1(
            X_s,
            y_tr[in_tr],
            None if v_tr is None else v_tr[in_tr],
            dataset,
            monotonic_signs,
            chosen_opt,
            best_gamma,
            seed,
            large_sample,
            label_smoothing,
        )
        oof_z_dz[in_va] = m_dz_f.predict_logits(X_v)
        oof_v_dz[in_va] = compute_laplace_fisher_variance(m_dz_f, X_s, X_v, dataset.sensitive_cols)

    ca_dz, cb_dz = fit_global_monotonic_calibration(oof_z_dz, y_tr)
    oof_p_dz = sigmoid(ca_dz * oof_z_dz + cb_dz)
    t_dz, hit_dz = select_shared_threshold(oof_p_dz, y_tr, sens_tr, max_dpd=0.22, use_exact_cutpoints=True)
    oof_m_dz = compute_all_metrics(y_tr, oof_p_dz, sens_tr, threshold=t_dz)
    oof_aurc_dz = compute_aurc(
        y_tr, oof_p_dz, threshold=t_dz, confidence_scores=compute_threshold_aligned_confidence(oof_p_dz, t_dz)
    )
    ep_dz = fit_error_prob_confidence_oof(oof_p_dz, oof_v_dz, y_tr, t_dz, seed=seed)

    # 3. Candidate B: Aligned-Fair Stage-2 OOF
    def _fit_af_sub(sub):
        X_s = X_tr.iloc[sub].reset_index(drop=True)
        y_s = y_tr[sub]
        v_s = None if v_tr is None else v_tr[sub]
        sens_s = sens_tr[sub]
        n_in = 3 if (np.sum(y_s == 0) >= 3 and np.sum(y_s == 1) >= 3) else 2
        skf_in = StratifiedKFold(n_splits=n_in, shuffle=True, random_state=seed + len(sub))
        oof_s1 = np.zeros(len(X_s), dtype=float)
        for j_tr, j_va in skf_in.split(X_s, y_s):
            ms1 = _fit_fard_v3_stage1(
                X_s.iloc[j_tr].reset_index(drop=True),
                y_s[j_tr],
                None if v_s is None else v_s[j_tr],
                dataset,
                monotonic_signs,
                chosen_opt,
                best_gamma,
                seed + len(sub),
                large_sample,
                label_smoothing,
            )
            oof_s1[j_va] = ms1.predict_logits(X_s.iloc[j_va].reset_index(drop=True))
        ca_s, cb_s = fit_global_monotonic_calibration(oof_s1, y_s)
        t_s, _ = select_shared_threshold(
            sigmoid(ca_s * oof_s1 + cb_s), y_s, sens_s, max_dpd=0.22, use_exact_cutpoints=True
        )
        c0_s = (float(logit(np.clip(t_s, 1e-6, 1.0 - 1e-6))) - cb_s) / max(ca_s, 1e-8)
        s1_full = _fit_fard_v3_stage1(
            X_s, y_s, v_s, dataset, monotonic_signs, chosen_opt, best_gamma, seed + len(sub), large_sample, label_smoothing
        )
        mod_af = aligned_fairness_debias_intervention(
            s1_full,
            X_s,
            dataset.sensitive_cols,
            X_cov_df=X_s,
            decision_logit_boundary=c0_s,
            cal_a=ca_s,
            cal_b=cb_s,
            eps_dpd=eps_dpd,
            eps_corr=eps_corr,
        )
        return s1_full, mod_af

    oof_z_af = np.zeros(len(X_tr), dtype=float)
    for in_tr, in_va in skf.split(X_tr, y_tr):
        X_v = X_tr.iloc[in_va].reset_index(drop=True)
        _, mod_af_f = _fit_af_sub(in_tr)
        oof_z_af[in_va] = mod_af_f.predict_logits(X_v)

    ca_af, cb_af = fit_global_monotonic_calibration(oof_z_af, y_tr)
    oof_p_af = sigmoid(ca_af * oof_z_af + cb_af)
    t_af, hit_af = select_shared_threshold(oof_p_af, y_tr, sens_tr, max_dpd=0.22, use_exact_cutpoints=True)
    oof_aurc_af = compute_aurc(
        y_tr, oof_p_af, threshold=t_af, confidence_scores=compute_threshold_aligned_confidence(oof_p_af, t_af)
    )
    # Aligned-Fair projects weights after Stage-1, so unprojected Stage-1 Laplace-Fisher variance is mismatched;
    # fall back cleanly to threshold-aligned confidence without Fisher re-ranking on the projected branch.
    ep_af = {"use_fisher": False, "threshold": float(t_af), "reason": "aligned_fair_projected"}

    # Fit full Stage-2 models once on X_tr
    dz_full = _fit_fard_v3_stage1(
        X_tr, y_tr, v_tr, dataset, monotonic_signs, chosen_opt, best_gamma, seed + len(X_tr), large_sample, label_smoothing
    )
    p_te_dz = np.asarray(sigmoid(ca_dz * dz_full.predict_logits(X_te) + cb_dz), dtype=float)
    v_te_dz = compute_laplace_fisher_variance(dz_full, X_tr, X_te, dataset.sensitive_cols)
    conf_dz_ep = predict_error_prob_confidence(p_te_dz, v_te_dz, ep_dz)
    p_cf_dz = _measure_max_cf_diff(
        lambda df: sigmoid(ca_dz * dz_full.predict_logits(df) + cb_dz),
        p_te_dz,
        X_te,
        dataset.sensitive_cols,
    )
    conf_cf_dz = _measure_max_cf_diff(
        lambda df: predict_error_prob_confidence(
            sigmoid(ca_dz * dz_full.predict_logits(df) + cb_dz),
            compute_laplace_fisher_variance(dz_full, X_tr, df, dataset.sensitive_cols),
            ep_dz,
        ),
        conf_dz_ep,
        X_te,
        dataset.sensitive_cols,
    )
    assert p_cf_dz < 1e-12, f"FARD v3 Direct-Zero CF=0 violated (max_diff={p_cf_dz})!"
    assert conf_cf_dz < 1e-12, f"FARD v3 ErrProb conf CF=0 violated (max_diff={conf_cf_dz})!"

    m_dz = compute_all_metrics(y_te, p_te_dz, sens_te, threshold=t_dz)
    m_dz["aurc_std"] = compute_aurc(y_te, p_te_dz, threshold=t_dz)
    m_dz["aurc_tstar"] = compute_aurc(
        y_te, p_te_dz, threshold=t_dz, confidence_scores=compute_threshold_aligned_confidence(p_te_dz, t_dz)
    )
    m_dz["aurc_errprob"] = compute_aurc(y_te, p_te_dz, threshold=t_dz, confidence_scores=conf_dz_ep)
    m_dz["aurc"] = m_dz["aurc_tstar"]
    m_dz["dpd_constraint_hit"] = 1.0 if hit_dz else 0.0
    m_dz["threshold"] = float(t_dz)
    m_dz["cf_max_diff"] = float(p_cf_dz)
    m_dz["cf_max_diff_errprob"] = float(conf_cf_dz)

    # Unified Stage-2 OOF selector decision (or forced Stage-2 mode)
    if force_stage2 == "aligned_fair":
        choose_dz = False
    elif force_stage2 == "direct_zero":
        choose_dz = True
    else:
        choose_dz = bool(oof_m_dz["dpd"] <= float(target_oof_dpd) and oof_aurc_dz <= oof_aurc_af + 0.002)
    cert_dz = (
        (np.asarray(sigmoid(ca_dz * dz_full.predict_logits(X_cert) + cb_dz), dtype=float), float(t_dz))
        if X_cert is not None
        else None
    )

    if choose_dz:
        m_uni = dict(m_dz)
        cert_uni = cert_dz
        ep_sel = ep_dz
        chosen_s2 = "direct_zero"
    else:
        _, af_full = _fit_af_sub(np.arange(len(X_tr)))
        p_te_af = np.asarray(sigmoid(ca_af * af_full.predict_logits(X_te) + cb_af), dtype=float)
        conf_af_ep = compute_threshold_aligned_confidence(p_te_af, t_af)
        p_cf_af = _measure_max_cf_diff(
            lambda df: sigmoid(ca_af * af_full.predict_logits(df) + cb_af),
            p_te_af,
            X_te,
            dataset.sensitive_cols,
        )
        conf_cf_af = _measure_max_cf_diff(
            lambda df: compute_threshold_aligned_confidence(
                sigmoid(ca_af * af_full.predict_logits(df) + cb_af),
                t_af,
            ),
            conf_af_ep,
            X_te,
            dataset.sensitive_cols,
        )
        assert p_cf_af < 1e-12, f"FARD v3 Aligned-Fair CF=0 violated (max_diff={p_cf_af})!"
        assert conf_cf_af < 1e-12, f"FARD v3 Aligned ErrProb CF=0 violated (max_diff={conf_cf_af})!"

        m_uni = compute_all_metrics(y_te, p_te_af, sens_te, threshold=t_af)
        m_uni["aurc_std"] = compute_aurc(y_te, p_te_af, threshold=t_af)
        m_uni["aurc_tstar"] = compute_aurc(
            y_te, p_te_af, threshold=t_af, confidence_scores=compute_threshold_aligned_confidence(p_te_af, t_af)
        )
        m_uni["aurc_errprob"] = compute_aurc(y_te, p_te_af, threshold=t_af, confidence_scores=conf_af_ep)
        m_uni["aurc"] = m_uni["aurc_tstar"]
        m_uni["dpd_constraint_hit"] = 1.0 if hit_af else 0.0
        m_uni["threshold"] = float(t_af)
        m_uni["cf_max_diff"] = float(p_cf_af)
        m_uni["cf_max_diff_errprob"] = float(conf_cf_af)
        cert_uni = (
            (np.asarray(sigmoid(ca_af * af_full.predict_logits(X_cert) + cb_af), dtype=float), float(t_af))
            if X_cert is not None
            else None
        )
        ep_sel = ep_af
        chosen_s2 = "aligned_fair"

    diag = {
        "seed": int(seed),
        "basis_opt": chosen_opt,
        "selected_gamma": float(best_gamma),
        "chosen_stage2": chosen_s2,
        "oof_dpd_dz": float(oof_m_dz["dpd"]),
        "oof_aurc_dz": float(oof_aurc_dz),
        "oof_aurc_af": float(oof_aurc_af),
        "errprob_use_fisher_dz": bool(ep_dz["use_fisher"]),
        "errprob_use_fisher_uni": bool(ep_sel["use_fisher"]),
        "errprob_use_fisher": bool(ep_sel["use_fisher"]),
        **fard_diag,
    }
    return m_dz, m_uni, diag, cert_dz, cert_uni


def _eb_and_cert_summary(
    name: str,
    y_cert: np.ndarray,
    sens_cert: np.ndarray,
    p_a: np.ndarray,
    t_a: float,
    p_b: np.ndarray,
    t_b: float,
    delta: float = 0.05,
) -> dict[str, float]:
    brier_a = (y_cert.astype(float) - p_a) ** 2
    brier_b = (y_cert.astype(float) - p_b) ** 2
    d_brier = brier_a - brier_b
    eb_ucb_brier = empirical_bernstein_ucb(d_brier, delta=delta, value_range=2.0)

    pred_a = (p_a >= t_a).astype(int)
    pred_b = (p_b >= t_b).astype(int)
    err_a = (pred_a != y_cert).astype(float)
    err_b = (pred_b != y_cert).astype(float)
    d_err = err_a - err_b
    eb_ucb_err = empirical_bernstein_ucb(d_err, delta=delta, value_range=2.0)

    g1 = sens_cert == 1
    g0 = sens_cert == 0
    dpd_a = abs(float(np.mean(pred_a[g1])) - float(np.mean(pred_a[g0])))
    dpd_b = abs(float(np.mean(pred_b[g1])) - float(np.mean(pred_b[g0])))
    return {
        "pair": name,
        "n_cert": int(len(y_cert)),
        "mean_brier_diff": float(np.mean(d_brier)),
        "eb_radius_brier": float(eb_ucb_brier - np.mean(d_brier)),
        "eb_ucb_brier": float(eb_ucb_brier),
        "mean_err01_diff": float(np.mean(d_err)),
        "eb_radius_01": float(eb_ucb_err - np.mean(d_err)),
        "eb_ucb_01": float(eb_ucb_err),
        "dpd_a_cert": float(dpd_a),
        "dpd_b_cert": float(dpd_b),
        "dpd_diff_cert": float(dpd_a - dpd_b),
    }


def run_part1_highpower_10seeds(client: CachedLLMClient) -> list[dict]:
    """Part 1: High-power 10-seed evaluation across Finance, Healthcare, Law."""
    domain_results: list[dict] = []
    for cfg in DOMAIN_CONFIGS:
        t0 = time.time()
        monotonic_signs = dict(cfg.get("monotonic_signs", {}))
        dataset, cached_train_idx, cached_test_idx, cached_train_verbal, _ = _reconstruct_domain_cache_pools(cfg, client)
        primary_sens = dataset.sensitive_cols[0]

        per_seed: dict[str, list[dict[str, float]]] = {}
        diag_hist: list[dict] = []

        for seed in SEEDS_10:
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
            X_te_flip = _flip_sensitive_df(X_te, dataset.sensitive_cols)

            def _fit_lgb_cf0(sub):
                df_s = _drop_sens(X_tr.iloc[sub], dataset.sensitive_cols)
                clf = LGBMClassifier(
                    n_estimators=80, max_depth=3, num_leaves=7, learning_rate=0.05,
                    subsample=0.85, colsample_bytree=0.85, min_child_samples=5, verbose=-1, random_state=seed,
                ).fit(df_s, y_tr[sub])
                return (lambda df: logit(np.clip(clf.predict_proba(_drop_sens(df, dataset.sensitive_cols))[:, 1], 1e-4, 1.0 - 1e-4))), clf

            def _fit_cat_cf0(sub):
                df_s = _drop_sens(X_tr.iloc[sub], dataset.sensitive_cols)
                clf = CatBoostClassifier(
                    iterations=120, depth=4, learning_rate=0.05, l2_leaf_reg=5.0, verbose=0, random_seed=seed,
                ).fit(df_s, y_tr[sub])
                return (lambda df: logit(np.clip(clf.predict_proba(_drop_sens(df, dataset.sensitive_cols))[:, 1], 1e-4, 1.0 - 1e-4))), clf

            def _fit_ebm_cf0(sub):
                df_s = _drop_sens(X_tr.iloc[sub], dataset.sensitive_cols)
                clf = ExplainableBoostingClassifier(
                    interactions=3, max_bins=16, outer_bags=4, learning_rate=0.03, max_rounds=300, n_jobs=1, random_state=seed,
                ).fit(df_s, y_tr[sub])
                return (lambda df: logit(np.clip(clf.predict_proba(_drop_sens(df, dataset.sensitive_cols))[:, 1], 1e-4, 1.0 - 1e-4))), clf

            def _fit_fairlearn_cf0(sub):
                df_s = _drop_sens(X_tr.iloc[sub], dataset.sensitive_cols)
                base_est = LGBMClassifier(
                    n_estimators=50, max_depth=3, num_leaves=7, learning_rate=0.05, min_child_samples=5, verbose=-1, random_state=seed,
                )
                eg = ExponentiatedGradient(
                    estimator=base_est, constraints=DemographicParity(difference_bound=0.10), max_iter=15,
                )
                eg.fit(df_s, y_tr[sub], sensitive_features=sens_tr[sub])
                return (lambda df: logit(np.clip(eg._pmf_predict(_drop_sens(df, dataset.sensitive_cols))[:, 1], 1e-4, 1.0 - 1e-4))), eg

            for bname, fn in [
                ("LightGBM-CF0", _fit_lgb_cf0),
                ("CatBoost-CF0", _fit_cat_cf0),
                ("EBM-CF0 (Glass-Box)", _fit_ebm_cf0),
                ("Fairlearn-EG (DP<=0.10, CF0)", _fit_fairlearn_cf0),
            ]:
                mb, _, _ = _eval_cf0_external_with_tstar(
                    bname, fn, X_tr, y_tr, sens_tr, X_te, y_te, sens_te, X_te_flip, dataset.sensitive_cols, seed
                )
                per_seed.setdefault(bname, []).append(mb)

            # FARD v2 (exact v2 basis selector + Aligned-Fair) evaluated with identical aurc_std, aurc_tstar & dpd_constraint_hit
            v2_raw_mode = _select_fard_v2_basis_mode(X_tr, y_tr, dataset, monotonic_signs, seed)
            v2_opt = "additive_hinge_v2" if v2_raw_mode == "additive_hinge" else "linear"
            _, m_v2, _, _, _ = _run_fard_v3_unified(
                X_tr, y_tr, v_tr, sens_tr, X_te, y_te, sens_te,
                dataset, monotonic_signs, seed,
                large_sample=False, label_smoothing=0.05,
                target_oof_dpd=0.15, eps_dpd=0.10, eps_corr=0.15,
                basis_opt=v2_opt, force_stage2="aligned_fair",
            )
            per_seed.setdefault("FARD v2 (Aligned-Fair)", []).append(m_v2)

            m_v3_dz, m_v3_uni, diag, _, _ = _run_fard_v3_unified(
                X_tr, y_tr, v_tr, sens_tr, X_te, y_te, sens_te,
                dataset, monotonic_signs, seed,
                large_sample=False, label_smoothing=0.05,
                target_oof_dpd=0.15, eps_dpd=0.10, eps_corr=0.15,
            )
            per_seed.setdefault("FARD v3 (GAM-Sparse Direct-Zero)", []).append(m_v3_dz)
            per_seed.setdefault("FARD v3 (GAM-Sparse Unified)", []).append(m_v3_uni)
            diag_hist.append(diag)

        agg = {k: _agg_metrics(v) for k, v in per_seed.items()}
        v3_key = "FARD v3 (GAM-Sparse Unified)"
        dz_key = "FARD v3 (GAM-Sparse Direct-Zero)"
        paired = {}
        for bkey in [
            "EBM-CF0 (Glass-Box)",
            "Fairlearn-EG (DP<=0.10, CF0)",
            "LightGBM-CF0",
            "CatBoost-CF0",
            "FARD v2 (Aligned-Fair)",
        ]:
            md_pair = {
                mk: _paired_stats(agg[v3_key][mk]["values"], agg[bkey][mk]["values"], lower_is_better=lb)
                for mk, lb in [("aurc_std", True), ("aurc_tstar", True), ("auroc", False), ("dpd", True), ("eod", True)]
            }
            md_pair["aurc_errprob_vs_base_tstar"] = _paired_stats(
                agg[v3_key]["aurc_errprob"]["values"], agg[bkey]["aurc_tstar"]["values"], lower_is_better=True
            )
            paired[bkey] = md_pair

        paired_errprob_self = {
            "v3_direct_zero": _paired_stats(
                agg[dz_key]["aurc_errprob"]["values"], agg[dz_key]["aurc_tstar"]["values"], lower_is_better=True
            ),
            "v3_unified": _paired_stats(
                agg[v3_key]["aurc_errprob"]["values"], agg[v3_key]["aurc_tstar"]["values"], lower_is_better=True
            ),
        }

        domain_results.append(
            {
                "domain": dataset.domain,
                "dataset": dataset.name,
                "n_seeds": len(SEEDS_10),
                "models": agg,
                "fard_v3_diag_summary": {
                    "basis_counts": {b: sum(1 for d in diag_hist if d["basis_opt"] == b) for b in sorted({d["basis_opt"] for d in diag_hist})},
                    "stage2_counts": {s: sum(1 for d in diag_hist if d["chosen_stage2"] == s) for s in sorted({d["chosen_stage2"] for d in diag_hist})},
                    "errprob_fisher_triggered_dz": sum(1 for d in diag_hist if d["errprob_use_fisher_dz"]),
                    "errprob_fisher_triggered_uni": sum(1 for d in diag_hist if d["errprob_use_fisher_uni"]),
                    "errprob_fisher_triggered": sum(1 for d in diag_hist if d["errprob_use_fisher"]),
                },
                "paired_vs_fard_v3": paired,
                "paired_errprob_vs_tstar_self": paired_errprob_self,
            }
        )
        print(
            f"[Part 1: {dataset.domain} 10-seed] FARDv3 AURC_std={agg[v3_key]['aurc_std']['mean']:.3f}, "
            f"AURC_t*={agg[v3_key]['aurc_tstar']['mean']:.3f}, ErrProb={agg[v3_key]['aurc_errprob']['mean']:.3f} ({time.time()-t0:.1f}s)"
        )
    return domain_results


def run_part2_acsincome_10cohorts() -> dict:
    """Part 2: High-power 10 completely disjoint cohorts of Folktables ACSIncome (N=40,000) + n_cert=3,000 EB."""
    t0_all = time.time()
    dataset = load_acs_income()
    primary_sens = dataset.sensitive_cols[0]
    perm = np.random.default_rng(2026).permutation(len(dataset.y))
    assert len(np.unique(perm[:43000])) == 43000, "Must have 43,000 disjoint indices!"

    cert_idx = perm[40000:43000]
    X_cert = dataset.X_df.iloc[cert_idx].reset_index(drop=True)
    y_cert = dataset.y[cert_idx]
    sens_cert = X_cert[primary_sens].to_numpy(dtype=int)

    per_cohort: dict[str, list[dict[str, float]]] = {}
    diag_hist: list[dict] = []
    cohort0_certs: dict[str, tuple[np.ndarray, float]] = {}

    for k in range(10):
        t0_c = time.time()
        seed = 42 + k
        train_idx = perm[4000 * k : 4000 * k + 2000]
        test_idx = perm[4000 * k + 2000 : 4000 * k + 4000]

        X_tr = dataset.X_df.iloc[train_idx].reset_index(drop=True)
        y_tr = dataset.y[train_idx]
        sens_tr = X_tr[primary_sens].to_numpy(dtype=int)

        X_te = dataset.X_df.iloc[test_idx].reset_index(drop=True)
        y_te = dataset.y[test_idx]
        sens_te = X_te[primary_sens].to_numpy(dtype=int)
        X_te_flip = _flip_sensitive_df(X_te, dataset.sensitive_cols)

        def _fit_lgb_cf0(sub):
            df_s = _drop_sens(X_tr.iloc[sub], dataset.sensitive_cols)
            clf = LGBMClassifier(
                n_estimators=80, max_depth=3, num_leaves=7, learning_rate=0.05,
                subsample=0.85, colsample_bytree=0.85, min_child_samples=5, verbose=-1, random_state=seed,
            ).fit(df_s, y_tr[sub])
            return (lambda df: logit(np.clip(clf.predict_proba(_drop_sens(df, dataset.sensitive_cols))[:, 1], 1e-4, 1.0 - 1e-4))), clf

        def _fit_cat_cf0(sub):
            df_s = _drop_sens(X_tr.iloc[sub], dataset.sensitive_cols)
            clf = CatBoostClassifier(
                iterations=120, depth=4, learning_rate=0.05, l2_leaf_reg=5.0, verbose=0, random_seed=seed,
            ).fit(df_s, y_tr[sub])
            return (lambda df: logit(np.clip(clf.predict_proba(_drop_sens(df, dataset.sensitive_cols))[:, 1], 1e-4, 1.0 - 1e-4))), clf

        def _fit_ebm_cf0(sub):
            df_s = _drop_sens(X_tr.iloc[sub], dataset.sensitive_cols)
            clf = ExplainableBoostingClassifier(
                interactions=3, max_bins=16, outer_bags=4, learning_rate=0.03, max_rounds=300, n_jobs=1, random_state=seed,
            ).fit(df_s, y_tr[sub])
            return (lambda df: logit(np.clip(clf.predict_proba(_drop_sens(df, dataset.sensitive_cols))[:, 1], 1e-4, 1.0 - 1e-4))), clf

        def _fit_fairlearn_cf0(sub):
            df_s = _drop_sens(X_tr.iloc[sub], dataset.sensitive_cols)
            base_est = LGBMClassifier(
                n_estimators=50, max_depth=3, num_leaves=7, learning_rate=0.05, min_child_samples=5, verbose=-1, random_state=seed,
            )
            eg = ExponentiatedGradient(
                estimator=base_est, constraints=DemographicParity(difference_bound=0.10), max_iter=15,
            )
            eg.fit(df_s, y_tr[sub], sensitive_features=sens_tr[sub])
            return (lambda df: logit(np.clip(eg._pmf_predict(_drop_sens(df, dataset.sensitive_cols))[:, 1], 1e-4, 1.0 - 1e-4))), eg

        def _fit_fard_v2_dz(sub):
            X_s = X_tr.iloc[sub].reset_index(drop=True)
            ns = float(len(X_s))
            cal = IDEACalibrator(
                mode="additive_hinge", l2_main=5.0 / ns, l2_hinge=10.0 / ns, em_iters=10, enforce_verbal_spacing=False, label_smoothing=0.0
            )
            cal.fit(X_s, None, dataset.binary_cols, dataset.continuous_cols, y_true=y_tr[sub], label_weight=1.0)
            mod = direct_zero_intervention(cal, dataset.sensitive_cols)
            return mod.predict_logits, mod

        for bname, fn in [
            ("LightGBM-CF0", _fit_lgb_cf0),
            ("CatBoost-CF0", _fit_cat_cf0),
            ("EBM-CF0 (Glass-Box)", _fit_ebm_cf0),
            ("Fairlearn-EG (DP<=0.10, CF0)", _fit_fairlearn_cf0),
            ("FARD v2 (1-Knot Direct-Zero)", _fit_fard_v2_dz),
        ]:
            mb, p_cert_b, t_cert_b = _eval_cf0_external_with_tstar(
                bname, fn, X_tr, y_tr, sens_tr, X_te, y_te, sens_te, X_te_flip,
                dataset.sensitive_cols, seed, X_cert=(X_cert if k == 0 else None),
            )
            per_cohort.setdefault(bname, []).append(mb)
            if k == 0 and p_cert_b is not None:
                cohort0_certs[bname] = (p_cert_b, t_cert_b)

        m_v3_dz, m_v3_uni, diag, cert_dz, cert_uni = _run_fard_v3_unified(
            X_tr, y_tr, None, sens_tr, X_te, y_te, sens_te,
            dataset, {}, seed,
            large_sample=True, label_smoothing=0.0,
            target_oof_dpd=0.08, eps_dpd=0.08, eps_corr=0.08,
            basis_opt=None,
            X_cert=(X_cert if k == 0 else None),
        )
        per_cohort.setdefault("FARD v3 (GAM-Sparse Direct-Zero)", []).append(m_v3_dz)
        per_cohort.setdefault("FARD v3 (GAM-Sparse Unified)", []).append(m_v3_uni)
        diag_hist.append(diag)
        if k == 0 and cert_dz is not None and cert_uni is not None:
            cohort0_certs["FARD v3 (GAM-Sparse Direct-Zero)"] = cert_dz
            cohort0_certs["FARD v3 (GAM-Sparse Unified)"] = cert_uni

        print(f"[Part 2: ACSIncome cohort {k}/9] done in {time.time() - t0_c:.1f}s (Unified={diag['chosen_stage2']})")

    agg = {k: _agg_metrics(v) for k, v in per_cohort.items()}
    paired = {}
    for focus_lbl, fkey in [
        ("v3_direct_zero", "FARD v3 (GAM-Sparse Direct-Zero)"),
        ("v3_unified", "FARD v3 (GAM-Sparse Unified)"),
    ]:
        paired[focus_lbl] = {}
        for bkey in [
            "EBM-CF0 (Glass-Box)",
            "Fairlearn-EG (DP<=0.10, CF0)",
            "LightGBM-CF0",
            "CatBoost-CF0",
            "FARD v2 (1-Knot Direct-Zero)",
        ]:
            md_pair = {
                mk: _paired_stats(agg[fkey][mk]["values"], agg[bkey][mk]["values"], lower_is_better=lb)
                for mk, lb in [("aurc_std", True), ("aurc_tstar", True), ("auroc", False), ("dpd", True), ("eod", True)]
            }
            md_pair["aurc_errprob_vs_base_tstar"] = _paired_stats(
                agg[fkey]["aurc_errprob"]["values"], agg[bkey]["aurc_tstar"]["values"], lower_is_better=True
            )
            paired[focus_lbl][bkey] = md_pair

    paired_errprob_self = {
        "v3_direct_zero": _paired_stats(
            agg["FARD v3 (GAM-Sparse Direct-Zero)"]["aurc_errprob"]["values"],
            agg["FARD v3 (GAM-Sparse Direct-Zero)"]["aurc_tstar"]["values"],
            lower_is_better=True,
        ),
        "v3_unified": _paired_stats(
            agg["FARD v3 (GAM-Sparse Unified)"]["aurc_errprob"]["values"],
            agg["FARD v3 (GAM-Sparse Unified)"]["aurc_tstar"]["values"],
            lower_is_better=True,
        ),
    }

    eb_certs = []
    for pname, ka, kb in [
        ("FARD v3 (Direct-Zero) - FARD v2 (Direct-Zero)", "FARD v3 (GAM-Sparse Direct-Zero)", "FARD v2 (1-Knot Direct-Zero)"),
        ("FARD v3 (Direct-Zero) - EBM-CF0", "FARD v3 (GAM-Sparse Direct-Zero)", "EBM-CF0 (Glass-Box)"),
        ("FARD v3 (Unified) - EBM-CF0", "FARD v3 (GAM-Sparse Unified)", "EBM-CF0 (Glass-Box)"),
    ]:
        pa, ta = cohort0_certs[ka]
        pb, tb = cohort0_certs[kb]
        eb_certs.append(_eb_and_cert_summary(pname, y_cert, sens_cert, pa, ta, pb, tb, delta=0.05))

    print(f"[Part 2: ACSIncome 10 Disjoint Cohorts] complete in {time.time() - t0_all:.1f}s")
    return {
        "domain": "Income (CA 2018)",
        "dataset": "acs_income",
        "n_cohorts": 10,
        "total_individuals": 40000,
        "n_cert_eb": 3000,
        "llm_distillation": False,
        "models": agg,
        "basis_counts": {b: sum(1 for d in diag_hist if d["basis_opt"] == b) for b in sorted({d["basis_opt"] for d in diag_hist})},
        "stage2_counts": {s: sum(1 for d in diag_hist if d["chosen_stage2"] == s) for s in sorted({d["chosen_stage2"] for d in diag_hist})},
        "errprob_fisher_triggered_dz": sum(1 for d in diag_hist if d["errprob_use_fisher_dz"]),
        "errprob_fisher_triggered_uni": sum(1 for d in diag_hist if d["errprob_use_fisher_uni"]),
        "errprob_fisher_triggered": sum(1 for d in diag_hist if d["errprob_use_fisher"]),
        "paired_vs_fard_v3": paired,
        "paired_errprob_vs_tstar_self": paired_errprob_self,
        "eb_certificates_n3000": eb_certs,
    }


def _plot_fig10(part1: list[dict], part2: dict, out_path: Path) -> None:
    plt.rcParams.update({"font.size": 8.6, "axes.titlesize": 9.5, "axes.labelsize": 8.6, "legend.fontsize": 7.2, "figure.dpi": 200})
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # Left: 10-seed 3-domain threshold-aligned AURC comparison
    ax_l = axes[0]
    dom_names = [d["domain"] for d in part1]
    bar_specs = [
        ("EBM-CF0 (Glass-Box)", "EBM-CF0", "#377eb8", "aurc_tstar"),
        ("Fairlearn-EG (DP<=0.10, CF0)", "Fairlearn-EG", "#ff7f00", "aurc_tstar"),
        ("FARD v2 (Aligned-Fair)", "FARD v2 (t*-aligned)", "#984ea3", "aurc_tstar"),
        ("FARD v3 (GAM-Sparse Unified)", "FARD v3 (t*-aligned)", "#e41a1c", "aurc_tstar"),
        ("FARD v3 (GAM-Sparse Unified)", "FARD v3 (ErrProb)", "#a65628", "aurc_errprob"),
    ]
    x = np.arange(len(dom_names))
    w = 0.155
    for idx, (mkey, lbl, col, metric_k) in enumerate(bar_specs):
        offset = (idx - (len(bar_specs) - 1) / 2.0) * w
        means = [d["models"][mkey][metric_k]["mean"] for d in part1]
        stds = [d["models"][mkey][metric_k]["std"] for d in part1]
        bars = ax_l.bar(x + offset, means, width=w * 0.92, yerr=stds, capsize=2.4, color=col, edgecolor="#222222", linewidth=0.5, label=lbl, alpha=0.92)
        for b, val, err in zip(bars, means, stds):
            ax_l.text(b.get_x() + b.get_width() / 2.0, val + err + 0.008, f"{val:.3f}", ha="center", va="bottom", fontsize=6.1, rotation=90)

    ax_l.set_xticks(x)
    ax_l.set_xticklabels([f"{d['domain']}\n({d['dataset']})" for d in part1])
    ax_l.set_ylabel("Selective Risk (AURC ↓)")
    ax_l.set_title("High-Power 10-Seed Evaluation: FARD v3 & Ranking Metrics")
    ax_l.set_ylim(0.0, 0.45)
    ax_l.grid(axis="y", alpha=0.28)
    ax_l.legend(loc="upper left", ncol=2, frameon=True)

    # Right: 10-disjoint-cohort ACSIncome DPD vs AURC_t*
    ax_r = axes[1]
    acs_m = part2["models"]
    pts = [
        ("LightGBM-CF0", "LightGBM-CF0", "#a65628", "^"),
        ("CatBoost-CF0", "CatBoost-CF0", "#4daf4a", "v"),
        ("EBM-CF0 (Glass-Box)", "EBM-CF0", "#377eb8", "s"),
        ("Fairlearn-EG (DP<=0.10, CF0)", "Fairlearn-EG", "#ff7f00", "D"),
        ("FARD v2 (1-Knot Direct-Zero)", "FARD v2 (1-Knot DZ)", "#984ea3", "^"),
        ("FARD v3 (GAM-Sparse Direct-Zero)", "FARD v3 (GAM-Sparse DZ)", "#e41a1c", "*"),
        ("FARD v3 (GAM-Sparse Unified)", "FARD v3 (Unified)", "#d95f02", "P"),
    ]
    offsets_r = {
        "LightGBM-CF0": (-8, -22),
        "CatBoost-CF0": (6, 18),
        "EBM-CF0": (10, -14),
        "Fairlearn-EG": (8, -3),
        "FARD v2 (1-Knot DZ)": (-44, 16),
        "FARD v3 (GAM-Sparse DZ)": (-6, 34),
        "FARD v3 (Unified)": (-34, -22),
    }
    ax_r.axvspan(0.0, 0.08, color="#e6f5c9", alpha=0.35, label="Strict Fair Zone (DPD≤0.08)")
    ax_r.axvline(0.08, color="#66a61e", linestyle="--", linewidth=1.0, alpha=0.8)

    xs, ys = [], []
    for mkey, lbl, col, mk in pts:
        st = acs_m[mkey]
        dpd = st["dpd"]["mean"]
        aurc = st["aurc_tstar"]["mean"]
        xs.append(dpd)
        ys.append(aurc)
        ms = 12 if mk == "*" else 7
        ax_r.plot(dpd, aurc, marker=mk, markersize=ms, linestyle="None", color=col, markeredgecolor="#222222", markeredgewidth=0.7, label=lbl)
        dx, dy = offsets_r.get(lbl, (6, 4))
        arrow = {"arrowstyle": "-", "color": "#777777", "lw": 0.6} if lbl != "Fairlearn-EG" else None
        ax_r.annotate(lbl, (dpd, aurc), xytext=(dx, dy), textcoords="offset points", fontsize=6.9, color="#222222", arrowprops=arrow)

    xspan = max(xs) - min(xs)
    yspan = max(ys) - min(ys)
    ax_r.set_xlim(max(0.0, min(xs) - 0.50 * max(xspan, 0.02)), max(xs) + 0.55 * max(xspan, 0.02))
    ax_r.set_ylim(min(ys) - 0.22 * yspan, max(ys) + 0.16 * yspan)
    ax_r.set_xlabel("Demographic Parity Difference on Sex (DPD ↓)")
    ax_r.set_ylabel("Threshold-Aligned Selective Risk (AURC_t* ↓)")
    ax_r.set_title("Folktables ACSIncome (10 Disjoint Cohorts, N=40,000)")
    ax_r.grid(alpha=0.28)
    ax_r.legend(loc="upper right", ncol=1, fontsize=6.8, frameon=True)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _write_markdown(payload: dict, out_md: Path) -> None:
    lines = [
        "# External SOTA v4 Benchmark: FARD v3 Upgrades (Zero New LLM API Calls)",
        "",
        f"Verified `cache_entries = {payload['cache_entries']}` (zero new LLM queries).",
        "",
        "## 1. High-Power 10-Seed Cross-Domain Benchmark (Threshold-Aligned Evaluation)",
        "",
        "| Domain | Model | CF Max Δp | Acc ↑ | Macro-F1 ↑ | AUROC ↑ | DPD ↓ | EOD ↓ | AURC_std ↓ | AURC_t* ↓ | AURC_ErrProb ↓ | DPD<=0.22 Hit |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for dom in payload["part1_small_10seed"]:
        for mname, st in dom["models"].items():
            ep = f"{st['aurc_errprob']['mean']:.3f}±{st['aurc_errprob']['std']:.3f}" if "aurc_errprob" in st else "---"
            lines.append(
                f"| {dom['domain']} (`{dom['dataset']}`) | {mname} | {st['cf_max_diff']['mean']:.4f} | "
                f"{st['accuracy']['mean']:.3f}±{st['accuracy']['std']:.3f} | "
                f"{st['macro_f1']['mean']:.3f}±{st['macro_f1']['std']:.3f} | "
                f"{st['auroc']['mean']:.3f}±{st['auroc']['std']:.3f} | "
                f"{st['dpd']['mean']:.3f}±{st['dpd']['std']:.3f} | "
                f"{st['eod']['mean']:.3f}±{st['eod']['std']:.3f} | "
                f"{st['aurc_std']['mean']:.3f}±{st['aurc_std']['std']:.3f} | "
                f"{st['aurc_tstar']['mean']:.3f}±{st['aurc_tstar']['std']:.3f} | "
                f"{ep} | {st['dpd_constraint_hit']['mean']:.2f} |"
            )

    lines.extend(["", "## 2. 10-Seed FARD v3 Diagnostics & Paired Tests vs. CF=0 Baselines", ""])
    for dom in payload["part1_small_10seed"]:
        ep_self = dom["paired_errprob_vs_tstar_self"]
        lines.append(
            f"- **{dom['domain']}**: `{dom['fard_v3_diag_summary']}`; ErrProb-vs-t* self: "
            f"DZ Δ={ep_self['v3_direct_zero']['mean_diff']:+.5f} (p={ep_self['v3_direct_zero']['p_ttest']:.4f}), "
            f"Uni Δ={ep_self['v3_unified']['mean_diff']:+.5f} (p={ep_self['v3_unified']['p_ttest']:.4f})"
        )
    lines.extend(
        [
            "",
            "| Domain | Baseline | AURC_t* Δ | Wins | p_ttest / p_perm(2s/1s) | ErrProb vs Base_t* Δ | p_ttest / p_perm(2s) | AUROC Δ | p_ttest | DPD Δ |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for dom in payload["part1_small_10seed"]:
        for bname, md in dom["paired_vs_fard_v3"].items():
            sa, se, su, sd = md["aurc_tstar"], md["aurc_errprob_vs_base_tstar"], md["auroc"], md["dpd"]
            lines.append(
                f"| {dom['domain']} | {bname} | {sa['mean_diff']:+.5f} | {sa['wins']}/{sa['ties']}/{sa['losses']} | "
                f"{sa['p_ttest']:.4f} / {sa['p_perm_two_sided']:.4f} / {sa['p_perm_one_sided']:.4f} | "
                f"{se['mean_diff']:+.5f} | {se['p_ttest']:.4f} / {se['p_perm_two_sided']:.4f} | "
                f"{su['mean_diff']:+.5f} | {su['p_ttest']:.4f} | {sd['mean_diff']:+.5f} |"
            )

    acs = payload["part2_acsincome_10cohort"]
    lines.extend(
        [
            "",
            (
                f"## 3. Folktables ACSIncome (10 Disjoint Cohorts, N={acs['total_individuals']:,}; "
                f"llm_distillation = False (v_tr=None, gamma=0); Basis={acs['basis_counts']}; "
                f"Stage-2={acs['stage2_counts']}; ErrProb Fisher DZ={acs['errprob_fisher_triggered_dz']}/10, "
                f"Uni={acs['errprob_fisher_triggered_uni']}/10)"
            ),
            "",
            "| Model | CF Max Δp | Acc ↑ | Macro-F1 ↑ | AUROC ↑ | ECE ↓ | DPD ↓ | EOD ↓ | AURC_std ↓ | AURC_t* ↓ | AURC_ErrProb ↓ | DPD<=0.22 Hit |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for mname, st in acs["models"].items():
        ep = f"{st['aurc_errprob']['mean']:.3f}±{st['aurc_errprob']['std']:.3f}" if "aurc_errprob" in st else "---"
        lines.append(
            f"| {mname} | {st['cf_max_diff']['mean']:.4f} | "
            f"{st['accuracy']['mean']:.3f}±{st['accuracy']['std']:.3f} | "
            f"{st['macro_f1']['mean']:.3f}±{st['macro_f1']['std']:.3f} | "
            f"{st['auroc']['mean']:.3f}±{st['auroc']['std']:.3f} | "
            f"{st['ece']['mean']:.3f}±{st['ece']['std']:.3f} | "
            f"{st['dpd']['mean']:.3f}±{st['dpd']['std']:.3f} | "
            f"{st['eod']['mean']:.3f}±{st['eod']['std']:.3f} | "
            f"{st['aurc_std']['mean']:.3f}±{st['aurc_std']['std']:.3f} | "
            f"{st['aurc_tstar']['mean']:.3f}±{st['aurc_tstar']['std']:.3f} | "
            f"{ep} | {st['dpd_constraint_hit']['mean']:.2f} |"
        )

    acs_ep_self = acs["paired_errprob_vs_tstar_self"]
    lines.extend(
        [
            "",
            "## 4. ACSIncome 10-Disjoint-Cohort Paired Tests (FARD v3 vs. FARD v2 & External SOTA)",
            "",
            (
                f"- **ErrProb vs t* Self-Comparison**: DZ Δ={acs_ep_self['v3_direct_zero']['mean_diff']:+.5f} "
                f"(p_ttest={acs_ep_self['v3_direct_zero']['p_ttest']:.4f}, p_perm={acs_ep_self['v3_direct_zero']['p_perm_two_sided']:.4f}); "
                f"Uni Δ={acs_ep_self['v3_unified']['mean_diff']:+.5f} "
                f"(p_ttest={acs_ep_self['v3_unified']['p_ttest']:.4f}, p_perm={acs_ep_self['v3_unified']['p_perm_two_sided']:.4f})"
            ),
            "",
            "| FARD v3 Variant | Baseline | AURC_t* Δ | Wins | p_ttest / p_perm(2s/1s) | ErrProb vs Base_t* Δ | p_ttest / p_perm(2s) | AUROC Δ | p_ttest | DPD Δ | p_ttest |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for arm, bdict in acs["paired_vs_fard_v3"].items():
        for bname, md in bdict.items():
            sa, se, su, sd = md["aurc_tstar"], md["aurc_errprob_vs_base_tstar"], md["auroc"], md["dpd"]
            lines.append(
                f"| {arm} | {bname} | {sa['mean_diff']:+.5f} | {sa['wins']}/{sa['ties']}/{sa['losses']} | "
                f"{sa['p_ttest']:.4f} / {sa['p_perm_two_sided']:.4f} / {sa['p_perm_one_sided']:.4f} | "
                f"{se['mean_diff']:+.5f} | {se['p_ttest']:.4f} / {se['p_perm_two_sided']:.4f} | "
                f"{su['mean_diff']:+.5f} | {su['p_ttest']:.4f} | {sd['mean_diff']:+.5f} | {sd['p_ttest']:.4f} |"
            )

    lines.extend(
        [
            "",
            "## 5. Real-Data Disjoint n_cert=3,000 Maurer-Pontil EB Bounds & Parity Check",
            "",
            "| Comparison Pair | Brier Diff | EB Radius(Brier) | EB UCB(Brier) | 0-1 Diff | EB Radius(0-1) | EB UCB(0-1) | Cert DPD (A / B / Diff) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for eb in acs["eb_certificates_n3000"]:
        lines.append(
            f"| {eb['pair']} | {eb['mean_brier_diff']:+.5f} | {eb['eb_radius_brier']:.5f} | {eb['eb_ucb_brier']:+.5f} | "
            f"{eb['mean_err01_diff']:+.5f} | {eb['eb_radius_01']:.5f} | {eb['eb_ucb_01']:+.5f} | "
            f"{eb['dpd_a_cert']:.3f} / {eb['dpd_b_cert']:.3f} / {eb['dpd_diff_cert']:+.3f} |"
        )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    out_dir = Path(OUTPUT_DIR)
    client = CachedLLMClient()
    cache_before = client.cache_count()
    assert cache_before == 1459, f"Expected cache_entries=1459, got {cache_before}"

    part1 = run_part1_highpower_10seeds(client)
    part2 = run_part2_acsincome_10cohorts()

    cache_after = client.cache_count()
    client.close()
    assert cache_after == 1459, f"Cache count mutated from 1459 to {cache_after}!"

    payload = {
        "cache_entries": int(cache_after),
        "part1_small_10seed": part1,
        "part2_acsincome_10cohort": part2,
    }
    out_json = out_dir / "sota_benchmark_v4.json"
    out_md = out_dir / "sota_benchmark_v4.md"
    out_fig = out_dir / "fig10_fard_v3_upgrades.png"
    ms_fig = Path(__file__).resolve().parents[2] / "manuscript" / "figures" / "fig10_fard_v3_upgrades.png"

    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_markdown(payload, out_md)
    _plot_fig10(part1, part2, out_fig)
    _plot_fig10(part1, part2, ms_fig)

    print(f"cache_entries={cache_after} (zero new API calls!)")
    print(f"Saved JSON: {out_json}")
    print(f"Saved MD: {out_md}")
    print(f"Saved Figure: {out_fig} and {ms_fig}")


if __name__ == "__main__":
    main()
