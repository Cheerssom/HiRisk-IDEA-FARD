"""Zero-API External SOTA Benchmark & FARD v2 Evaluation (LightGBM, CatBoost, EBM, Fairlearn EG)."""

from __future__ import annotations

import json
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
from catboost import CatBoostClassifier
from fairlearn.reductions import DemographicParity, ExponentiatedGradient
from interpret.glassbox import ExplainableBoostingClassifier
from lightgbm import LGBMClassifier
from scipy.special import expit as sigmoid
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from hirisk_idea.config import OUTPUT_DIR
from hirisk_idea.core import (
    IDEACalibrator,
    aligned_fairness_debias_intervention,
    compute_aurc,
    compute_epistemic_confidence,
    compute_laplace_fisher_variance,
    direct_zero_intervention,
    estimate_teacher_oof_variance,
    fit_global_monotonic_calibration,
    measure_counterfactual_flip_diff,
    sample_wise_fisher_weights,
    select_epistemic_lambda_oof,
    select_risk_controlled_gamma,
    select_shared_threshold,
)
from hirisk_idea.eval import compute_all_metrics
from hirisk_idea.eval.fard_ablation_and_stats import (
    _agg_metrics,
    _paired_stats,
    _reconstruct_domain_cache_pools,
)
from hirisk_idea.llm import CachedLLMClient
from hirisk_idea.run_journal_experiments import (
    DOMAIN_CONFIGS,
    SEEDS,
    _eval_with_equal_budget,
    _fit_fard_pipeline,
    _fit_v3_pipeline,
)


def _drop_sens(df, sensitive_cols: list[str]):
    drop_cols = [c for c in sensitive_cols if c in df.columns]
    return df.drop(columns=drop_cols) if drop_cols else df


def _flip_sensitive_df(df, sensitive_cols: list[str]):
    out = df.copy()
    for scol in sensitive_cols:
        if scol in out.columns:
            out[scol] = 1.0 - out[scol].astype(float)
    return out


def _select_fard_v2_basis_mode(
    X_tr,
    y_tr: np.ndarray,
    dataset,
    monotonic_signs: dict[str, int],
    seed: int,
) -> str:
    """Strictly inside X_tr, select between linear and L2-regularized additive_hinge via OOF Brier."""
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    brier_by_mode: dict[str, float] = {}
    for mode in ("linear", "additive_hinge"):
        oof_z = np.zeros(len(X_tr), dtype=float)
        for in_tr, in_va in skf.split(X_tr, y_tr):
            X_s = X_tr.iloc[in_tr].reset_index(drop=True)
            cal = IDEACalibrator(
                mode=mode,
                l2_main=0.05,
                l2_hinge=0.80,
                em_iters=10,
                monotonic_signs=monotonic_signs,
                enforce_verbal_spacing=False,
            )
            cal.fit(X_s, None, dataset.binary_cols, dataset.continuous_cols, y_true=y_tr[in_tr], label_weight=1.0)
            mod = direct_zero_intervention(cal, dataset.sensitive_cols)
            oof_z[in_va] = mod.predict_logits(X_tr.iloc[in_va].reset_index(drop=True))
        ca, cb = fit_global_monotonic_calibration(oof_z, y_tr)
        oof_p = sigmoid(ca * oof_z + cb)
        brier_by_mode[mode] = float(np.mean((y_tr.astype(float) - oof_p) ** 2))

    # Pick additive_hinge only when it beats linear cleanly in OOF Brier; otherwise stay parsimonious linear.
    return "additive_hinge" if brier_by_mode["additive_hinge"] < brier_by_mode["linear"] - 1e-4 else "linear"


def _fit_fard_v2_stage1(
    X_sub,
    y_sub: np.ndarray,
    v_sub: np.ndarray,
    dataset,
    monotonic_signs: dict[str, int],
    basis_mode: str,
    gamma: float,
    seed_local: int,
    prior_n0: float = 20.0,
    prior_sigma_sq: float = 1.5,
) -> IDEACalibrator:
    cal0 = IDEACalibrator(
        mode=basis_mode,
        l2_main=0.05,
        l2_hinge=0.80,
        em_iters=10,
        monotonic_signs=monotonic_signs,
        enforce_verbal_spacing=False,
    )
    cal0.fit(X_sub, None, dataset.binary_cols, dataset.continuous_cols, y_true=y_sub, label_weight=1.0)
    mod0 = direct_zero_intervention(cal0, dataset.sensitive_cols)
    if gamma <= 0.0:
        return mod0

    sigma_llm_sq = estimate_teacher_oof_variance(
        v_sub, y_sub, seed=seed_local, prior_n0=prior_n0, prior_sigma_sq=prior_sigma_sq
    )
    v_stu = compute_laplace_fisher_variance(mod0, X_sub, X_sub, dataset.sensitive_cols)
    w_i = sample_wise_fisher_weights(v_stu, sigma_llm_sq, gamma)
    cal_f = IDEACalibrator(
        mode=basis_mode,
        l2_main=0.05,
        l2_hinge=0.80,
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


def _fit_fard_v2_pipeline(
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
    eps_dpd: float = 0.10,
    eps_corr: float = 0.15,
) -> tuple[dict[str, float], dict[str, float], dict]:
    """HiRisk-IDEA-FARD v2: OOF GAM basis + EB-shrunk variance + risk gate + nested Aligned-Fair + Epistemic-AURC."""
    basis_mode = _select_fard_v2_basis_mode(X_tr, y_tr, dataset, monotonic_signs, seed)
    gammas = (0.0, 0.5, 1.0, 2.0, 4.0)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof_logits_by_g = {g: np.zeros(len(X_tr), dtype=float) for g in gammas}

    for in_tr, in_va in skf.split(X_tr, y_tr):
        X_s = X_tr.iloc[in_tr].reset_index(drop=True)
        X_v = X_tr.iloc[in_va].reset_index(drop=True)
        y_s = y_tr[in_tr]
        v_s = v_tr[in_tr]
        for g in gammas:
            mod_g = _fit_fard_v2_stage1(X_s, y_s, v_s, dataset, monotonic_signs, basis_mode, g, seed)
            oof_logits_by_g[g][in_va] = mod_g.predict_logits(X_v)

    oof_brier_by_g: dict[float, np.ndarray] = {}
    for g in gammas:
        ca_g, cb_g = fit_global_monotonic_calibration(oof_logits_by_g[g], y_tr)
        p_g = sigmoid(ca_g * oof_logits_by_g[g] + cb_g)
        oof_brier_by_g[g] = (y_tr.astype(float) - p_g) ** 2

    best_gamma, fard_diag = select_risk_controlled_gamma(oof_brier_by_g, delta=0.10, tau_risk=0.003, use_eb=False)

    def _fit_stage2_nested(sub):
        X_s = X_tr.iloc[sub].reset_index(drop=True)
        y_s = y_tr[sub]
        v_s = v_tr[sub]
        sens_s = sens_tr[sub]

        n_in_splits = 3 if (np.sum(y_s == 0) >= 3 and np.sum(y_s == 1) >= 3) else 2
        skf_in = StratifiedKFold(n_splits=n_in_splits, shuffle=True, random_state=seed + len(sub))
        oof_s1 = np.zeros(len(X_s), dtype=float)
        for j_tr, j_va in skf_in.split(X_s, y_s):
            mod_in = _fit_fard_v2_stage1(
                X_s.iloc[j_tr].reset_index(drop=True),
                y_s[j_tr],
                v_s[j_tr],
                dataset,
                monotonic_signs,
                basis_mode,
                best_gamma,
                seed + len(sub),
            )
            oof_s1[j_va] = mod_in.predict_logits(X_s.iloc[j_va].reset_index(drop=True))
        ca_s, cb_s = fit_global_monotonic_calibration(oof_s1, y_s)
        t_s, _ = select_shared_threshold(
            sigmoid(ca_s * oof_s1 + cb_s), y_s, sens_s, max_dpd=0.22, use_exact_cutpoints=True
        )
        c0_s = (float(logit(np.clip(t_s, 1e-6, 1.0 - 1e-6))) - cb_s) / max(ca_s, 1e-8)

        stage1_full = _fit_fard_v2_stage1(
            X_s, y_s, v_s, dataset, monotonic_signs, basis_mode, best_gamma, seed + len(sub)
        )
        mod = aligned_fairness_debias_intervention(
            stage1_full,
            X_s,
            dataset.sensitive_cols,
            X_cov_df=X_s,
            decision_logit_boundary=c0_s,
            cal_a=ca_s,
            cal_b=cb_s,
            eps_dpd=eps_dpd,
            eps_corr=eps_corr,
        )
        return stage1_full, mod

    # Outer 3-fold OOF collecting both calibrated logits and OOF Fisher leverage v_stu strictly inside X_tr
    oof_logits = np.zeros(len(X_tr), dtype=float)
    oof_v_stu = np.zeros(len(X_tr), dtype=float)
    for in_tr, in_va in skf.split(X_tr, y_tr):
        X_s = X_tr.iloc[in_tr].reset_index(drop=True)
        X_v = X_tr.iloc[in_va].reset_index(drop=True)
        s1_fold, mod_fold = _fit_stage2_nested(in_tr)
        oof_logits[in_va] = mod_fold.predict_logits(X_v)
        oof_v_stu[in_va] = compute_laplace_fisher_variance(s1_fold, X_s, X_v, dataset.sensitive_cols)

    cal_a, cal_b = fit_global_monotonic_calibration(oof_logits, y_tr)
    oof_probs_cal = sigmoid(cal_a * oof_logits + cal_b)
    t_star, _ = select_shared_threshold(oof_probs_cal, y_tr, sens_tr, max_dpd=0.22, use_exact_cutpoints=True)
    best_lam, v_ref = select_epistemic_lambda_oof(y_tr, oof_probs_cal, oof_v_stu, t_star)

    s1_all, mod_all = _fit_stage2_nested(np.arange(len(X_tr)))
    mod_all.cal_a_ = cal_a
    mod_all.cal_b_ = cal_b
    mod_all.decision_threshold_ = t_star

    p_te = np.asarray(sigmoid(cal_a * mod_all.predict_logits(X_te) + cal_b), dtype=float)
    v_te = compute_laplace_fisher_variance(s1_all, X_tr, X_te, dataset.sensitive_cols)
    conf_te_epi = compute_epistemic_confidence(p_te, v_te, v_ref, best_lam)

    # Bit-level CF=0 assertions on predictions AND epistemic confidence scores
    X_te_flip = _flip_sensitive_df(X_te, dataset.sensitive_cols)
    p_te_flip = np.asarray(sigmoid(cal_a * mod_all.predict_logits(X_te_flip) + cal_b), dtype=float)
    v_te_flip = compute_laplace_fisher_variance(s1_all, X_tr, X_te_flip, dataset.sensitive_cols)
    conf_te_epi_flip = compute_epistemic_confidence(p_te_flip, v_te_flip, v_ref, best_lam)
    assert np.array_equal(p_te, p_te_flip), "FARD v2 probability CF=0 violated!"
    assert np.array_equal(p_te >= t_star, p_te_flip >= t_star), "FARD v2 decision CF=0 violated!"
    assert np.array_equal(conf_te_epi, conf_te_epi_flip), "FARD v2 Epistemic confidence CF=0 violated!"

    m_std = compute_all_metrics(y_te, p_te, sens_te, threshold=t_star)
    m_std["aurc"] = compute_aurc(y_te, p_te, threshold=t_star)
    m_std["cf_max_diff"], _ = measure_counterfactual_flip_diff(mod_all.predict_proba, X_te, dataset.sensitive_cols)

    m_epi = dict(m_std)
    m_epi["aurc"] = compute_aurc(y_te, p_te, threshold=t_star, confidence_scores=conf_te_epi)

    sigma_shrunk_full = estimate_teacher_oof_variance(
        v_tr, y_tr, seed=seed, prior_n0=20.0, prior_sigma_sq=1.5
    )
    meta = {
        "seed": int(seed),
        "basis_mode": basis_mode,
        "selected_gamma": float(best_gamma),
        "epistemic_lambda": float(best_lam),
        "v_ref_median": float(v_ref),
        "sigma_llm_eb_shrunk": float(sigma_shrunk_full),
        **fard_diag,
    }
    return m_std, m_epi, meta


def _run_few_label_v2(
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
    labeled_frac: float,
) -> dict[str, dict[str, float]]:
    """Compare Pure-Label, Semi-Sup, FARD v1, and FARD v2 (EB-Shrunk + Dynamic EM + Epistemic-AURC)."""
    n_tr = len(X_tr)
    if labeled_frac >= 1.0 - 1e-9:
        obs_mask = np.ones(n_tr, dtype=bool)
    else:
        n_obs = max(8, int(round(labeled_frac * n_tr)))
        obs_pos, _ = train_test_split(
            np.arange(n_tr), train_size=n_obs, stratify=y_tr, random_state=seed + int(round(labeled_frac * 1000))
        )
        obs_mask = np.zeros(n_tr, dtype=bool)
        obs_mask[np.sort(obs_pos)] = True

    obs_idx = np.where(obs_mask)[0]
    unlab_idx = np.where(~obs_mask)[0]
    y_tr_sentinel = np.where(obs_mask, y_tr, -1)
    n_splits_obs = 3 if (np.sum(y_tr[obs_idx] == 0) >= 3 and np.sum(y_tr[obs_idx] == 1) >= 3) else 2
    skf_obs = StratifiedKFold(n_splits=n_splits_obs, shuffle=True, random_state=seed)

    def _new_cal(mode: str = "linear") -> IDEACalibrator:
        return IDEACalibrator(
            mode=mode, l2_main=0.05, l2_hinge=0.80, monotonic_signs=monotonic_signs, enforce_verbal_spacing=False
        )

    def _eval_arm(fit_fold_fn, fit_full_fn, use_epistemic_aurc: bool = False) -> dict[str, float]:
        oof_z = np.zeros(len(obs_idx), dtype=float)
        oof_v = np.zeros(len(obs_idx), dtype=float)
        for in_tr_loc, in_va_loc in skf_obs.split(obs_idx, y_tr[obs_idx]):
            tr_rows = obs_idx[in_tr_loc]
            va_rows = obs_idx[in_va_loc]
            mod_fold = fit_fold_fn(tr_rows)
            X_va = X_tr.iloc[va_rows].reset_index(drop=True)
            oof_z[in_va_loc] = mod_fold.predict_logits(X_va)
            if use_epistemic_aurc:
                oof_v[in_va_loc] = compute_laplace_fisher_variance(
                    mod_fold, X_tr.iloc[tr_rows].reset_index(drop=True), X_va, dataset.sensitive_cols
                )
        ca, cb = fit_global_monotonic_calibration(oof_z, y_tr[obs_idx])
        oof_p = sigmoid(ca * oof_z + cb)
        t_st, _ = select_shared_threshold(oof_p, y_tr[obs_idx], sens_tr[obs_idx], max_dpd=0.22, use_exact_cutpoints=True)
        mod_full = fit_full_fn()
        prob_te = sigmoid(ca * mod_full.predict_logits(X_te) + cb)
        res = compute_all_metrics(y_te, prob_te, sens_te, threshold=t_st)
        if use_epistemic_aurc:
            lam_fl, v_ref_fl = select_epistemic_lambda_oof(y_tr[obs_idx], oof_p, oof_v, t_st)
            v_te_fl = compute_laplace_fisher_variance(
                mod_full, X_tr.iloc[obs_idx].reset_index(drop=True), X_te, dataset.sensitive_cols
            )
            conf_te = compute_epistemic_confidence(prob_te, v_te_fl, v_ref_fl, lam_fl)
            res["aurc"] = compute_aurc(y_te, prob_te, threshold=t_st, confidence_scores=conf_te)
        else:
            res["aurc"] = compute_aurc(y_te, prob_te, threshold=t_st)
        return res

    def _fit_pure(tr_rows: np.ndarray) -> IDEACalibrator:
        cal = _new_cal()
        cal.fit(
            X_tr.iloc[tr_rows].reset_index(drop=True), None, dataset.binary_cols, dataset.continuous_cols,
            y_true=y_tr[tr_rows], label_weight=1.0,
        )
        return direct_zero_intervention(cal, dataset.sensitive_cols)

    def _fit_semisup(obs_tr_rows: np.ndarray) -> IDEACalibrator:
        tr_all = np.concatenate([obs_tr_rows, unlab_idx])
        fold_mask = np.concatenate([np.ones(len(obs_tr_rows), dtype=bool), np.zeros(len(unlab_idx), dtype=bool)])
        cal = _new_cal()
        cal.fit(
            X_tr.iloc[tr_all].reset_index(drop=True), v_tr[tr_all], dataset.binary_cols, dataset.continuous_cols,
            y_true=y_tr_sentinel[tr_all], label_weight=0.70, y_mask=fold_mask,
        )
        return direct_zero_intervention(cal, dataset.sensitive_cols)

    def _fit_fard_v1_fl(obs_tr_rows: np.ndarray) -> IDEACalibrator:
        teacher = _fit_pure(obs_tr_rows)
        sigma_llm = estimate_teacher_oof_variance(v_tr[obs_tr_rows], y_tr[obs_tr_rows], seed=seed)
        X_obs_sub = X_tr.iloc[obs_tr_rows].reset_index(drop=True)
        v_stu_obs = compute_laplace_fisher_variance(teacher, X_obs_sub, X_obs_sub, dataset.sensitive_cols)
        w_obs = sample_wise_fisher_weights(v_stu_obs, sigma_llm, gamma=2.0)
        if len(unlab_idx) == 0:
            cal = _new_cal()
            cal.fit(X_obs_sub, v_tr[obs_tr_rows], dataset.binary_cols, dataset.continuous_cols, y_true=y_tr[obs_tr_rows], label_weight=(1.0 - w_obs))
            return direct_zero_intervention(cal, dataset.sensitive_cols)
        X_unlab = X_tr.iloc[unlab_idx].reset_index(drop=True)
        w_unlab = sample_wise_fisher_weights(compute_laplace_fisher_variance(teacher, X_obs_sub, X_unlab, dataset.sensitive_cols), sigma_llm, gamma=2.0)
        p_stu_unlab = teacher.predict_proba(X_unlab)
        tr_all = np.concatenate([obs_tr_rows, unlab_idx])
        fold_mask = np.concatenate([np.ones(len(obs_tr_rows), dtype=bool), np.zeros(len(unlab_idx), dtype=bool)])
        cal = _new_cal()
        cal.fit(
            X_tr.iloc[tr_all].reset_index(drop=True),
            v_tr[tr_all],
            dataset.binary_cols,
            dataset.continuous_cols,
            y_true=y_tr_sentinel[tr_all],
            label_weight=np.concatenate([1.0 - w_obs, np.zeros(len(unlab_idx), dtype=float)]),
            y_mask=fold_mask,
            unlabeled_student_probs=np.concatenate([np.full(len(obs_tr_rows), 0.5), p_stu_unlab]),
            unlabeled_llm_weights=np.concatenate([np.zeros(len(obs_tr_rows)), w_unlab]),
        )
        return direct_zero_intervention(cal, dataset.sensitive_cols)

    # FARD v2 Semi-Sup: EB-shrunk sigma_llm^2 + dynamic EM co-adaptation (no frozen tiny-n pseudo-labels) + Epistemic-AURC
    prior_n0 = max(15.0, 0.20 * float(n_tr))

    def _fit_fard_v2_fl(obs_tr_rows: np.ndarray) -> IDEACalibrator:
        teacher = _fit_pure(obs_tr_rows)
        sigma_llm = estimate_teacher_oof_variance(
            v_tr[obs_tr_rows], y_tr[obs_tr_rows], seed=seed, prior_n0=prior_n0, prior_sigma_sq=1.5
        )
        X_obs_sub = X_tr.iloc[obs_tr_rows].reset_index(drop=True)
        v_stu_obs = compute_laplace_fisher_variance(teacher, X_obs_sub, X_obs_sub, dataset.sensitive_cols)
        w_obs = sample_wise_fisher_weights(v_stu_obs, sigma_llm, gamma=2.0)
        if len(unlab_idx) == 0:
            cal = _new_cal()
            cal.fit(
                X_obs_sub, v_tr[obs_tr_rows], dataset.binary_cols, dataset.continuous_cols,
                y_true=y_tr[obs_tr_rows], label_weight=(1.0 - w_obs),
            )
            return direct_zero_intervention(cal, dataset.sensitive_cols)
        X_unlab = X_tr.iloc[unlab_idx].reset_index(drop=True)
        v_stu_unlab = compute_laplace_fisher_variance(teacher, X_obs_sub, X_unlab, dataset.sensitive_cols)
        w_unlab = sample_wise_fisher_weights(v_stu_unlab, sigma_llm, gamma=2.0)
        tr_all = np.concatenate([obs_tr_rows, unlab_idx])
        fold_mask = np.concatenate([np.ones(len(obs_tr_rows), dtype=bool), np.zeros(len(unlab_idx), dtype=bool)])
        cal = _new_cal()
        cal.fit(
            X_tr.iloc[tr_all].reset_index(drop=True),
            v_tr[tr_all],
            dataset.binary_cols,
            dataset.continuous_cols,
            y_true=y_tr_sentinel[tr_all],
            label_weight=np.concatenate([1.0 - w_obs, np.zeros(len(unlab_idx), dtype=float)]),
            y_mask=fold_mask,
            unlabeled_llm_weights=np.concatenate([np.zeros(len(obs_tr_rows)), w_unlab]),
            use_dynamic_em_unlabeled=True,
        )
        return direct_zero_intervention(cal, dataset.sensitive_cols)

    return {
        "Pure-Label (Masked)": _eval_arm(_fit_pure, lambda: _fit_pure(obs_idx), use_epistemic_aurc=False),
        "Semi-Sup (+LLM Verbal)": _eval_arm(_fit_semisup, lambda: _fit_semisup(obs_idx), use_epistemic_aurc=False),
        "FARD v1 (Few-Label)": _eval_arm(_fit_fard_v1_fl, lambda: _fit_fard_v1_fl(obs_idx), use_epistemic_aurc=False),
        "FARD v2 (EB-Shrunk + DynEM)": _eval_arm(_fit_fard_v2_fl, lambda: _fit_fard_v2_fl(obs_idx), use_epistemic_aurc=False),
    }


def _plot_fig8(domains_res: list[dict], out_path: Path) -> None:
    plt.rcParams.update({"font.size": 8.6, "axes.titlesize": 9.8, "axes.labelsize": 8.8})
    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.4))
    focus_models = [
        ("LogisticRegression (+Cal/t*)", "LR (CF>0)", "#999999", "x"),
        ("LightGBM (+Cal/t*)", "LGBM (CF>0)", "#e78ac3", "^"),
        ("CatBoost (+Cal/t*)", "CatBoost (CF>0)", "#a6d854", "v"),
        ("EBM-CF0 (Glass-Box SOTA, Drop-S +Cal/t*)", "EBM-CF0", "#386cb0", "s"),
        ("Fairlearn-EG (LightGBM, DP<=0.10, CF=0)", "Fairlearn-EG (CF0)", "#d95f02", "D"),
        ("HiRisk-IDEA v3 (Adaptive + Aligned-Fair)", "HiRisk v3 (CF0)", "#7570b3", "P"),
        ("HiRisk-IDEA-FARD v1", "FARD v1 (CF0)", "#66c2a5", "o"),
        ("HiRisk-IDEA-FARD v2 (GAM + EB-Shrink, Std Conf)", "FARD v2 (CF0)", "#1b9e77", "*"),
    ]
    offsets = {
        "Finance": {
            "LR (CF>0)": (6, 3),
            "LGBM (CF>0)": (-52, 2),
            "CatBoost (CF>0)": (-18, 7),
            "EBM-CF0": (6, 3),
            "Fairlearn-EG (CF0)": (6, 4),
            "HiRisk v3 (CF0)": (7, 5),
            "FARD v1 (CF0)": (7, -2),
            "FARD v2 (CF0)": (-8, -13),
        },
        "Healthcare": {
            "LR (CF>0)": (6, -3),
            "LGBM (CF>0)": (6, -4),
            "CatBoost (CF>0)": (-30, 8),
            "EBM-CF0": (6, 3),
            "Fairlearn-EG (CF0)": (6, 3),
            "HiRisk v3 (CF0)": (7, 4),
            "FARD v1 (CF0)": (-58, 6),
            "FARD v2 (CF0)": (-10, -13),
        },
        "Law": {
            "LR (CF>0)": (-46, -4),
            "LGBM (CF>0)": (-56, -2),
            "CatBoost (CF>0)": (6, 4),
            "EBM-CF0": (6, 3),
            "Fairlearn-EG (CF0)": (-35, -12),
            "HiRisk v3 (CF0)": (-18, -13),
            "FARD v1 (CF0)": (7, -6),
            "FARD v2 (CF0)": (7, 4),
        },
    }

    for ax, dom in zip(axes, domains_res):
        m5 = dom["models_5seed"]
        dname = dom["domain"]
        ax.axvspan(0.0, 0.15, color="#e6f5c9", alpha=0.35, label="Fair Zone (DPD≤0.15)")
        ax.axvline(0.15, color="#66a61e", linestyle="--", linewidth=1.0, alpha=0.8)

        y_vals = []
        for mkey, short_lbl, col, mk in focus_models:
            st = m5[mkey]
            dpd = st["dpd"]["mean"]
            aurc = st["aurc"]["mean"]
            y_vals.append(aurc)
            msize = 12 if mk == "*" else 7
            ax.plot(dpd, aurc, marker=mk, markersize=msize, linestyle="None", color=col, markeredgecolor="#222222", markeredgewidth=0.7, label=short_lbl)
            dx_pt, dy_pt = offsets.get(dname, {}).get(short_lbl, (5, 3))
            ax.annotate(short_lbl, (dpd, aurc), xytext=(dx_pt, dy_pt), textcoords="offset points", fontsize=7.0, color="#222222")

        y_span = max(y_vals) - min(y_vals)
        ax.set_ylim(min(y_vals) - 0.14 * y_span, max(y_vals) + 0.12 * y_span)

        ax.set_xlabel("Demographic Parity Difference (DPD ↓)")
        ax.set_ylabel("Selective Risk (AURC ↓)")
        ax.set_title(f"{dom['domain']} ({dom['dataset']}): Fairness vs. AURC")
        ax.grid(alpha=0.28)
        x_lo, x_hi = ax.get_xlim()
        ax.set_xlim(max(-0.01, x_lo - 0.01), x_hi + 0.06)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=5, fontsize=7.6, frameon=True)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    out_dir = Path(OUTPUT_DIR)
    client = CachedLLMClient()
    domain_results: list[dict] = []

    for cfg in DOMAIN_CONFIGS:
        domain = cfg["domain"]
        monotonic_signs = dict(cfg.get("monotonic_signs", {}))
        dataset, cached_train_idx, cached_test_idx, cached_train_verbal, _ = _reconstruct_domain_cache_pools(cfg, client)
        primary_sens = dataset.sensitive_cols[0]

        idx_all = np.arange(len(dataset.X_df))
        idx_train_pool, idx_rest = train_test_split(idx_all, test_size=0.40, stratify=dataset.y, random_state=42)
        _, idx_test_pool = train_test_split(idx_rest, test_size=0.60, stratify=dataset.y[idx_rest], random_state=42)
        del idx_train_pool, idx_test_pool

        per_seed: dict[str, list[dict[str, float]]] = {}
        fard_v2_meta_hist: list[dict] = []
        per_seed_few_label: dict[str, dict[str, list[dict[str, float]]]] = {}

        for seed in SEEDS:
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

            def _record_external(name: str, fit_fn, is_cf0: bool = False):
                m_cal, _, p_cal, t_st, _ = _eval_with_equal_budget(
                    fit_fn, X_tr, y_tr, sens_tr, X_te, y_te, sens_te, seed, use_exact_cutpoints=True
                )
                if is_cf0:
                    pred_fn_full, _ = fit_fn(np.arange(len(X_tr)))
                    assert np.allclose(pred_fn_full(X_te), pred_fn_full(X_te_flip), atol=1e-12), f"{name} violated CF=0!"
                    m_cal["cf_max_diff"] = 0.0
                else:
                    pred_fn_full, _ = fit_fn(np.arange(len(X_tr)))
                    p1 = sigmoid(pred_fn_full(X_te))
                    p2 = sigmoid(pred_fn_full(X_te_flip))
                    m_cal["cf_max_diff"] = float(np.max(np.abs(p1 - p2)))
                per_seed.setdefault(name, []).append(m_cal)

            # 1. LogisticRegression
            def _fit_lr(sub):
                sc = StandardScaler()
                Xs = sc.fit_transform(X_tr.iloc[sub].to_numpy(dtype=float))
                clf = LogisticRegression(max_iter=1000, random_state=seed).fit(Xs, y_tr[sub])
                return (lambda df: clf.decision_function(sc.transform(df.to_numpy(dtype=float)))), clf

            # 2. XGBoost
            def _fit_xgb(sub):
                clf = XGBClassifier(
                    n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.85,
                    colsample_bytree=0.85, eval_metric="logloss", random_state=seed,
                ).fit(X_tr.iloc[sub].to_numpy(dtype=float), y_tr[sub])
                return (lambda df: logit(np.clip(clf.predict_proba(df.to_numpy(dtype=float))[:, 1], 1e-4, 1.0 - 1e-4))), clf

            # 3-4. LightGBM (Full & CF0)
            def _fit_lgb(sub, drop_s: bool = False):
                df_s = _drop_sens(X_tr.iloc[sub], dataset.sensitive_cols) if drop_s else X_tr.iloc[sub]
                clf = LGBMClassifier(
                    n_estimators=80, max_depth=3, num_leaves=7, learning_rate=0.05,
                    subsample=0.85, colsample_bytree=0.85, min_child_samples=5, verbose=-1, random_state=seed,
                ).fit(df_s, y_tr[sub])
                return (lambda df: logit(np.clip(clf.predict_proba(_drop_sens(df, dataset.sensitive_cols) if drop_s else df)[:, 1], 1e-4, 1.0 - 1e-4))), clf

            # 5-6. CatBoost (Full & CF0)
            def _fit_cat(sub, drop_s: bool = False):
                df_s = _drop_sens(X_tr.iloc[sub], dataset.sensitive_cols) if drop_s else X_tr.iloc[sub]
                clf = CatBoostClassifier(
                    iterations=120, depth=4, learning_rate=0.05, l2_leaf_reg=5.0, verbose=0, random_seed=seed,
                ).fit(df_s, y_tr[sub])
                return (lambda df: logit(np.clip(clf.predict_proba(_drop_sens(df, dataset.sensitive_cols) if drop_s else df)[:, 1], 1e-4, 1.0 - 1e-4))), clf

            # 7. EBM-CF0 (Glass-Box SOTA)
            def _fit_ebm(sub):
                df_s = _drop_sens(X_tr.iloc[sub], dataset.sensitive_cols)
                clf = ExplainableBoostingClassifier(
                    interactions=3, max_bins=16, outer_bags=4, learning_rate=0.03, max_rounds=300, random_state=seed,
                ).fit(df_s, y_tr[sub])
                return (lambda df: logit(np.clip(clf.predict_proba(_drop_sens(df, dataset.sensitive_cols))[:, 1], 1e-4, 1.0 - 1e-4))), clf

            # 8. Fairlearn ExponentiatedGradient (LGBM + DemographicParity<=0.10, CF0)
            def _fit_fairlearn_eg(sub):
                df_s = _drop_sens(X_tr.iloc[sub], dataset.sensitive_cols)
                base_est = LGBMClassifier(
                    n_estimators=50, max_depth=3, num_leaves=7, learning_rate=0.05,
                    min_child_samples=5, verbose=-1, random_state=seed,
                )
                eg = ExponentiatedGradient(
                    estimator=base_est,
                    constraints=DemographicParity(difference_bound=0.10),
                    max_iter=15,
                )
                eg.fit(df_s, y_tr[sub], sensitive_features=sens_tr[sub])
                return (lambda df: logit(np.clip(eg._pmf_predict(_drop_sens(df, dataset.sensitive_cols))[:, 1], 1e-4, 1.0 - 1e-4))), eg

            _record_external("LogisticRegression (+Cal/t*)", _fit_lr, is_cf0=False)
            _record_external("XGBoost (+Cal/t*)", _fit_xgb, is_cf0=False)
            _record_external("LightGBM (+Cal/t*)", lambda sub: _fit_lgb(sub, drop_s=False), is_cf0=False)
            _record_external("LightGBM-CF0 (Drop-S +Cal/t*)", lambda sub: _fit_lgb(sub, drop_s=True), is_cf0=True)
            _record_external("CatBoost (+Cal/t*)", lambda sub: _fit_cat(sub, drop_s=False), is_cf0=False)
            _record_external("CatBoost-CF0 (Drop-S +Cal/t*)", lambda sub: _fit_cat(sub, drop_s=True), is_cf0=True)
            _record_external("EBM-CF0 (Glass-Box SOTA, Drop-S +Cal/t*)", _fit_ebm, is_cf0=True)
            _record_external("Fairlearn-EG (LightGBM, DP<=0.10, CF=0)", _fit_fairlearn_eg, is_cf0=True)

            # 9. HiRisk-IDEA v3
            m_v3, _, _, _, v3_obj, _ = _fit_v3_pipeline(
                X_tr, y_tr, v_tr, sens_tr, X_te, y_te, sens_te, dataset, monotonic_signs, seed
            )
            m_v3["cf_max_diff"], _ = measure_counterfactual_flip_diff(v3_obj.predict_proba, X_te, dataset.sensitive_cols)
            per_seed.setdefault("HiRisk-IDEA v3 (Adaptive + Aligned-Fair)", []).append(m_v3)

            # 10. HiRisk-IDEA-FARD v1
            m_f1, _, _, _, f1_obj, _ = _fit_fard_pipeline(
                X_tr, y_tr, v_tr, sens_tr, X_te, y_te, sens_te, dataset, monotonic_signs, seed
            )
            m_f1["cf_max_diff"], _ = measure_counterfactual_flip_diff(f1_obj.predict_proba, X_te, dataset.sensitive_cols)
            per_seed.setdefault("HiRisk-IDEA-FARD v1", []).append(m_f1)

            # 11-12. HiRisk-IDEA-FARD v2 (Std Conf & Epistemic-AURC)
            m_f2_std, m_f2_epi, f2_meta = _fit_fard_v2_pipeline(
                X_tr, y_tr, v_tr, sens_tr, X_te, y_te, sens_te, dataset, monotonic_signs, seed
            )
            per_seed.setdefault("HiRisk-IDEA-FARD v2 (GAM + EB-Shrink, Std Conf)", []).append(m_f2_std)
            per_seed.setdefault("HiRisk-IDEA-FARD v2 (+Epistemic-AURC)", []).append(m_f2_epi)
            fard_v2_meta_hist.append(f2_meta)

            # Few-Label v2 Comparison
            for lfrac in (0.20, 0.50, 1.00):
                fl_res = _run_few_label_v2(
                    X_tr, y_tr, v_tr, sens_tr, X_te, y_te, sens_te, dataset, monotonic_signs, seed, lfrac
                )
                bucket = per_seed_few_label.setdefault(f"{lfrac:.2f}", {})
                for ak, av in fl_res.items():
                    bucket.setdefault(ak, []).append(av)

        agg_models = {k: _agg_metrics(v) for k, v in per_seed.items()}
        agg_fl = {
            fk: {mk: _agg_metrics(mv) for mk, mv in mdict.items()}
            for fk, mdict in per_seed_few_label.items()
        }

        # Paired tests & Pareto dominance under CF=0 & Fair-Compliant check
        f2_key = "HiRisk-IDEA-FARD v2 (GAM + EB-Shrink, Std Conf)"
        baselines_cmp = [
            "EBM-CF0 (Glass-Box SOTA, Drop-S +Cal/t*)",
            "Fairlearn-EG (LightGBM, DP<=0.10, CF=0)",
            "LightGBM-CF0 (Drop-S +Cal/t*)",
            "CatBoost-CF0 (Drop-S +Cal/t*)",
            "HiRisk-IDEA v3 (Adaptive + Aligned-Fair)",
            "HiRisk-IDEA-FARD v1",
        ]
        paired_vs_ext = {}
        for bkey in baselines_cmp:
            paired_vs_ext[bkey] = {
                mk: _paired_stats(agg_models[f2_key][mk]["values"], agg_models[bkey][mk]["values"], lower_is_better=lb)
                for mk, lb in [("aurc", True), ("auroc", False), ("dpd", True)]
            }

        # Strict Pareto audit in (AUROC up, AURC down, DPD down) across all other 11 models
        f2_auc = agg_models[f2_key]["auroc"]["mean"]
        f2_aurc = agg_models[f2_key]["aurc"]["mean"]
        f2_dpd = agg_models[f2_key]["dpd"]["mean"]
        pareto_strict_dom = 0
        pareto_is_nondom = True
        pareto_cf0_eligible = []
        for mname, st in agg_models.items():
            if mname == f2_key:
                continue
            b_auc, b_aurc, b_dpd, b_cf = st["auroc"]["mean"], st["aurc"]["mean"], st["dpd"]["mean"], st["cf_max_diff"]["mean"]
            if (f2_auc >= b_auc - 1e-6 and f2_aurc <= b_aurc + 1e-6 and f2_dpd <= b_dpd + 1e-6) and (
                f2_auc > b_auc + 1e-6 or f2_aurc < b_aurc - 1e-6 or f2_dpd < b_dpd - 1e-6
            ):
                pareto_strict_dom += 1
            if (b_auc >= f2_auc and b_aurc <= f2_aurc and b_dpd <= f2_dpd) and (
                b_auc > f2_auc or b_aurc < f2_aurc or b_dpd < f2_dpd
            ) and b_cf < 1e-9:
                pareto_is_nondom = False
            if b_cf < 1e-9 and b_dpd <= 0.15:
                pareto_cf0_eligible.append(mname)

        domain_results.append(
            {
                "domain": dataset.domain,
                "dataset": dataset.name,
                "models_5seed": agg_models,
                "fard_v2_meta": fard_v2_meta_hist,
                "few_label_v2_5seed": agg_fl,
                "paired_vs_fard_v2": paired_vs_ext,
                "pareto_summary": {
                    "strictly_dominated_models": pareto_strict_dom,
                    "nondominated_among_cf0": pareto_is_nondom,
                    "cf0_fair15_baselines": pareto_cf0_eligible,
                },
            }
        )
        print(f"[{dataset.domain}] Completed 12-model SOTA v2 benchmark + Few-Label v2!")

    cache_total = client.cache_count()
    client.close()
    assert cache_total == 1459, f"Cache count mutated from 1459 to {cache_total}!"

    out_json = out_dir / "sota_benchmark_v2.json"
    out_md = out_dir / "sota_benchmark_v2.md"
    out_fig = out_dir / "fig8_sota_pareto_v2.png"
    payload = {"cache_entries": int(cache_total), "domains": domain_results}
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_markdown(payload, out_md)
    _plot_fig8(domain_results, out_fig)
    print(f"[SOTA Benchmark v2] cache_entries={cache_total} (zero new API calls!)")
    print(f"Saved JSON: {out_json}")
    print(f"Saved MD: {out_md}")
    print(f"Saved Figure: {out_fig}")


def _write_markdown(payload: dict, out_md: Path) -> None:
    lines = [
        "# External SOTA Benchmark & FARD v2 Evaluation (Zero New LLM API Calls)",
        "",
        f"Verified `cache_entries = {payload['cache_entries']}` (zero new LLM queries).",
        "",
        "## 1. Main 12-Model SOTA Benchmark (5-Seed Mean ± Std, Equal Calibration & t* Budget)",
        "",
        "| Domain | Model | CF Max Δp | Acc ↑ | Macro-F1 ↑ | AUROC ↑ | ECE ↓ | DPD ↓ | EOD ↓ | AURC ↓ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for dom in payload["domains"]:
        for mname, st in dom["models_5seed"].items():
            cf_str = f"{st['cf_max_diff']['mean']:.4f}"
            lines.append(
                f"| {dom['domain']} (`{dom['dataset']}`) | {mname} | {cf_str} | "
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
            "## 2. FARD v2 Basis, Gating & Epistemic Lambda Selection Across Seeds",
            "",
            "| Domain | Seed | Selected Basis | γ_sel / γ_unc | Epistemic λ | CLT UCB (`rep_g`) | σ²_llm (EB-shrunk) |",
            "| :--- | :---: | :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for dom in payload["domains"]:
        for meta in dom["fard_v2_meta"]:
            lines.append(
                f"| {dom['domain']} | {meta['seed']} | `{meta['basis_mode']}` | "
                f"{meta['selected_gamma']:.1f} / {meta['unconstrained_best_gamma']:.1f} | "
                f"{meta['epistemic_lambda']:.2f} | {meta['clt_ucb']:+.5f} | {meta['sigma_llm_eb_shrunk']:.3f} |"
            )

    lines.extend(
        [
            "",
            "## 3. FARD v2 (GAM + EB-Shrink, Std Conf) vs. External & Internal Baselines (5-Seed Paired Tests)",
            "",
            "| Domain | Baseline | AURC Δ (FARDv2−Base) | AURC Wins | p_ttest / p_perm(2s/1s) | AUROC Δ | p_ttest (AUROC) | DPD Δ |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for dom in payload["domains"]:
        for bname, mdict in dom["paired_vs_fard_v2"].items():
            sa = mdict["aurc"]
            su = mdict["auroc"]
            sd = mdict["dpd"]
            lines.append(
                f"| {dom['domain']} | {bname} | {sa['mean_diff']:+.5f} | {sa['wins']}/{sa['ties']}/{sa['losses']} | "
                f"{sa['p_ttest']:.4f} / {sa['p_perm_two_sided']:.4f} / {sa['p_perm_one_sided']:.4f} | "
                f"{su['mean_diff']:+.5f} | {su['p_ttest']:.4f} | {sd['mean_diff']:+.5f} |"
            )

    lines.extend(
        [
            "",
            "## 4. Few-Label Cold-Start v2 (Pure vs. Semi-Sup vs. FARD v1 vs. FARD v2 Dynamic EM)",
            "",
            "| Domain | Labeled Frac | Model | AUROC ↑ | Macro-F1 ↑ | ECE ↓ | AURC ↓ |",
            "| :--- | :---: | :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for dom in payload["domains"]:
        for fk in ("0.20", "0.50", "1.00"):
            for mname, st in dom["few_label_v2_5seed"][fk].items():
                lines.append(
                    f"| {dom['domain']} | {float(fk):.0%} | {mname} | "
                    f"{st['auroc']['mean']:.3f}±{st['auroc']['std']:.3f} | "
                    f"{st['macro_f1']['mean']:.3f}±{st['macro_f1']['std']:.3f} | "
                    f"{st['ece']['mean']:.3f}±{st['ece']['std']:.3f} | "
                    f"{st['aurc']['mean']:.3f}±{st['aurc']['std']:.3f} |"
                )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
