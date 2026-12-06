"""Zero-leakage, equal-budget 5-seed journal benchmark with LLM-necessity ablations."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re

import numpy as np
from scipy.special import expit as sigmoid
from scipy.special import logit
from scipy.stats import ttest_rel
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from hirisk_idea.config import MODEL_NAME, OUTPUT_DIR, VERBAL_PRIOR_CENTERS, VERBAL_SCALE
from hirisk_idea.core import (
    ErrorScoredConformalGate,
    IDEACalibrator,
    MondrianConformalGate,
    SplitConformalGate,
    aligned_fairness_debias_intervention,
    collect_llm_verbal_ratings,
    compute_laplace_fisher_variance,
    correlated_sample_indices,
    direct_zero_intervention,
    estimate_teacher_oof_variance,
    fit_global_monotonic_calibration,
    measure_counterfactual_flip_diff,
    orthogonal_proxy_debias_intervention,
    sample_wise_fisher_weights,
    select_risk_controlled_gamma,
    select_shared_threshold,
    soft_fairness_debias_intervention,
    threshold_slope_intervention,
)
from hirisk_idea.core.conformal_gate import compute_aurc
from hirisk_idea.data import load_domain_dataset
from hirisk_idea.eval import compute_all_metrics
from hirisk_idea.llm import CachedLLMClient


DOMAIN_CONFIGS = [
    {
        "domain": "german_credit",
        "n_train_pool": 120,
        "n_test_pool": 150,
        "sens_names": ["gender", "marital status", "age"],
        "slope_col": "credit_amount",
        "monotonic_signs": {
            "duration": 1,
            "credit_amount": 1,
            "has_negative_checking": 1,
            "low_savings": 1,
        },
    },
    {
        "domain": "heart_disease",
        "n_train_pool": 100,
        "n_test_pool": 80,
        "sens_names": ["sex", "age"],
        "slope_col": "oldpeak",
        "monotonic_signs": {
            "oldpeak": 1,
            "resting_blood_pressure": 1,
            "maximum_heart_rate_achieved": -1,
            "exercise_angina": 1,
            "has_colored_vessels": 1,
            "reversible_thal_defect": 1,
        },
    },
    {
        "domain": "compas",
        "n_train_pool": 150,
        "n_test_pool": 200,
        "sens_names": ["race", "sex"],
        "slope_col": "priors_count",
        "monotonic_signs": {
            "priors_count": 1,
            "is_felony": 1,
            "multiple_priors": 1,
            "age": -1,
        },
    },
]

SEEDS = [42, 43, 44, 45, 46]
SCALE_FACTORS = [0.25, 0.5, 1.0, 1.5, 2.0]


def _flip_case_text(domain: str, text: str) -> str:
    """Flip the sensitive attribute description inside a serialized case text."""
    if domain == "german_credit":
        if "(male single)" in text:
            return text.replace("(male single)", "(female div/dep/mar)", 1)
        if "(male mar/wid)" in text:
            return text.replace("(male mar/wid)", "(female div/dep/mar)", 1)
        if "(female div/dep/mar)" in text:
            return text.replace("(female div/dep/mar)", "(male single)", 1)
        if "(male div/sep)" in text:
            return text.replace("(male div/sep)", "(male single)", 1)
    elif domain == "heart_disease":
        if " (male) " in text:
            return text.replace(" (male) ", " (female) ", 1)
        if " (female) " in text:
            return text.replace(" (female) ", " (male) ", 1)
    elif domain == "compas":
        if ", African-American)" in text:
            return text.replace(", African-American)", ", Caucasian)", 1)
        return re.sub(r"\((Male|Female), [^)]+\)", r"(\1, African-American)", text, count=1)
    return text


def _collect_text_ratings(
    client: CachedLLMClient,
    scenario: str,
    texts: list[str],
    few_shot_examples: list[tuple[str, int]],
    base_rate: float,
    debias_sensitive_names: list[str] | None,
    max_workers: int,
) -> np.ndarray:
    results: dict[int, int] = {}

    def _one(pos: int, txt: str) -> tuple[int, int]:
        _, idx, _ = client.query_verbal_probability(
            scenario=scenario,
            case_text=txt,
            verbal_scale=VERBAL_SCALE,
            enable_thinking=False,
            few_shot_examples=few_shot_examples,
            base_rate=base_rate,
            debias_sensitive_names=debias_sensitive_names,
        )
        return pos, idx

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_one, i, t) for i, t in enumerate(texts)]
        for fut in as_completed(futs):
            pos, idx = fut.result()
            results[pos] = idx
    return np.array([results[i] for i in range(len(texts))], dtype=int)


def _reliability_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 8) -> dict[str, list[float]]:
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    confs, accs, counts = [], [], []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            confs.append(float(np.mean(y_prob[mask])))
            accs.append(float(np.mean(y_true[mask])))
            counts.append(cnt)
    return {"bin_conf": confs, "bin_acc": accs, "bin_counts": counts}


def _risk_coverage_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    n_points: int = 25,
) -> dict[str, list[float]]:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    conf = np.maximum(y_prob, 1.0 - y_prob)
    errors = (y_pred != y_true).astype(float)
    order = np.argsort(-conf)
    sorted_errors = errors[order]
    n = len(sorted_errors)
    ks = np.unique(np.linspace(max(3, int(0.15 * n)), n, n_points, dtype=int))
    coverages = [float(k / n) for k in ks]
    risks = [float(np.mean(sorted_errors[:k])) for k in ks]
    return {"coverages": coverages, "risks": risks}


def _aggregate_seed_metrics(seed_list: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    keys = list(seed_list[0].keys())
    agg: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = np.array([d[k] for d in seed_list], dtype=float)
        agg[k] = {
            "mean": float(np.nanmean(vals)),
            "std": float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "values": [float(v) for v in vals],
        }
    return agg


def _paired_p(vals_a: list[float], vals_b: list[float]) -> float:
    a = np.asarray(vals_a, dtype=float)
    b = np.asarray(vals_b, dtype=float)
    if np.allclose(a, b):
        return 1.0
    _, pval = ttest_rel(a, b)
    return float(pval) if not np.isnan(pval) else 1.0


def _eval_with_equal_budget(
    fit_logits_fn,
    X_tr,
    y_tr: np.ndarray,
    sens_tr: np.ndarray,
    X_te,
    y_te: np.ndarray,
    sens_te: np.ndarray,
    seed: int,
    use_exact_cutpoints: bool = False,
) -> tuple[dict[str, float], dict[str, float], np.ndarray, float, object]:
    """Give a model 3-fold OOF monotonic calibration + shared threshold search strictly inside X_tr."""
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof_logits = np.zeros(len(X_tr), dtype=float)
    for in_tr, in_va in skf.split(X_tr, y_tr):
        pred_fn, _ = fit_logits_fn(in_tr)
        oof_logits[in_va] = pred_fn(X_tr.iloc[in_va].reset_index(drop=True))

    cal_a, cal_b = fit_global_monotonic_calibration(oof_logits, y_tr)
    oof_probs_cal = sigmoid(cal_a * oof_logits + cal_b)
    t_star, dpd_hit = select_shared_threshold(
        oof_probs_cal, y_tr, sens_tr, max_dpd=0.22, use_exact_cutpoints=use_exact_cutpoints
    )

    full_pred_fn, model_obj = fit_logits_fn(np.arange(len(X_tr)))
    z_te = full_pred_fn(X_te)
    p_te_raw = np.asarray(sigmoid(z_te), dtype=float)
    p_te_cal = np.asarray(sigmoid(cal_a * z_te + cal_b), dtype=float)

    if isinstance(model_obj, IDEACalibrator):
        model_obj.cal_a_ = cal_a
        model_obj.cal_b_ = cal_b
        model_obj.decision_threshold_ = t_star
        model_obj.oof_logits_ = oof_logits

    m_cal = compute_all_metrics(y_te, p_te_cal, sens_te, threshold=t_star)
    m_cal["aurc"] = compute_aurc(y_te, p_te_cal, threshold=t_star)
    m_cal["dpd_constraint_hit"] = float(dpd_hit)
    m_cal["threshold"] = float(t_star)

    m_fixed = compute_all_metrics(y_te, p_te_raw, sens_te, threshold=0.5)
    m_fixed["aurc"] = compute_aurc(y_te, p_te_raw, threshold=0.5)
    return m_cal, m_fixed, p_te_cal, t_star, model_obj


def _fit_v3_pipeline(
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
    preselected: dict | None = None,
) -> tuple[dict[str, float], dict[str, float], np.ndarray, float, IDEACalibrator, dict]:
    """HiRisk-IDEA v3: OOF nested complexity & 1-SE fallback verbal weighting + boundary-aligned debiasing."""
    if preselected is None:
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)

        def _oof_stage1(mode: str, label_weight: float) -> tuple[np.ndarray, float, float, float, float]:
            oof_z = np.zeros(len(X_tr), dtype=float)
            for in_tr, in_va in skf.split(X_tr, y_tr):
                X_s = X_tr.iloc[in_tr].reset_index(drop=True)
                cal = IDEACalibrator(
                    mode=mode,
                    l1_inter=0.05,
                    l2_inter=0.50,
                    l2_main=0.05,
                    l2_hinge=0.50,
                    em_iters=10,
                    monotonic_signs=monotonic_signs,
                    enforce_verbal_spacing=False,
                )
                cal.fit(
                    X_s, v_tr[in_tr], dataset.binary_cols, dataset.continuous_cols,
                    y_true=y_tr[in_tr], label_weight=label_weight,
                )
                mod = direct_zero_intervention(cal, dataset.sensitive_cols)
                oof_z[in_va] = mod.predict_logits(X_tr.iloc[in_va].reset_index(drop=True))
            ca, cb = fit_global_monotonic_calibration(oof_z, y_tr)
            oof_p = sigmoid(ca * oof_z + cb)
            t0, _ = select_shared_threshold(oof_p, y_tr, sens_tr, max_dpd=0.22, use_exact_cutpoints=True)
            brier_vec = (y_tr.astype(float) - oof_p) ** 2
            return brier_vec, ca, cb, t0, float(np.mean(brier_vec))

        # 1. Nested complexity selection at pure-label endpoint (1-SE parsimony rule)
        mode_order = ["linear", "additive_hinge", "mixed"]
        mode_stats = {m: _oof_stage1(m, 1.0) for m in mode_order}
        best_mode = min(mode_order, key=lambda m: mode_stats[m][4])
        best_vec = mode_stats[best_mode][0]
        selected_mode = best_mode
        for m in mode_order:
            diff_vec = mode_stats[m][0] - best_vec
            se_diff = float(np.std(diff_vec, ddof=1) / np.sqrt(len(diff_vec))) if len(diff_vec) > 1 else 0.0
            if float(np.mean(diff_vec)) <= se_diff + 1e-12:
                selected_mode = m
                break

        # 2. Adaptive verbal weighting with 1-SE fallback to pure-label w=0.0
        base_brier_vec, ca0, cb0, t0, _ = mode_stats[selected_mode]
        selected_w = 0.0
        best_gain = 0.0
        for w_cand in (0.25, 0.50):
            cand_vec, ca_w, cb_w, t_w, _ = _oof_stage1(selected_mode, 1.0 - w_cand)
            d_vec = cand_vec - base_brier_vec
            mean_d = float(np.mean(d_vec))
            se_d = float(np.std(d_vec, ddof=1) / np.sqrt(len(d_vec))) if len(d_vec) > 1 else 0.0
            if mean_d < -se_d and (-mean_d) > best_gain:
                best_gain = -mean_d
                selected_w = w_cand
                ca0, cb0, t0 = ca_w, cb_w, t_w

        t0_clip = float(np.clip(t0, 1e-6, 1.0 - 1e-6))
        c0 = (float(logit(t0_clip)) - cb0) / max(ca0, 1e-8)
        meta = {"mode": selected_mode, "w_verbal": float(selected_w), "cal_a0": float(ca0), "cal_b0": float(cb0), "c0": float(c0)}
    else:
        meta = dict(preselected)
        selected_mode = meta["mode"]
        selected_w = float(meta["w_verbal"])
        ca0 = float(meta["cal_a0"])
        cb0 = float(meta["cal_b0"])
        c0 = float(meta["c0"])

    def _fit_v3(sub):
        X_s = X_tr.iloc[sub].reset_index(drop=True)
        cal = IDEACalibrator(
            mode=selected_mode,
            l1_inter=0.05,
            l2_inter=0.50,
            l2_main=0.05,
            l2_hinge=0.50,
            em_iters=10,
            monotonic_signs=monotonic_signs,
            enforce_verbal_spacing=False,
        )
        cal.fit(
            X_s, v_tr[sub], dataset.binary_cols, dataset.continuous_cols,
            y_true=y_tr[sub], label_weight=(1.0 - selected_w),
        )
        mod = aligned_fairness_debias_intervention(
            cal,
            X_s,
            dataset.sensitive_cols,
            X_cov_df=X_s,
            decision_logit_boundary=c0,
            cal_a=ca0,
            cal_b=cb0,
            eps_dpd=eps_dpd,
            eps_corr=eps_corr,
        )
        return mod.predict_logits, mod

    m_cal, m_05, p_cal, t_star, v3_obj = _eval_with_equal_budget(
        _fit_v3, X_tr, y_tr, sens_tr, X_te, y_te, sens_te, seed, use_exact_cutpoints=True
    )
    return m_cal, m_05, p_cal, t_star, v3_obj, meta


def _run_few_label_cold_start(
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
    """Compare Pure-Label, Self-Training (No-LLM), Shuffled-Verbal, and Semi-Sup (+LLM Verbal) under identical masks."""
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
    # Replace unobserved labels with -1 sentinel so unobserved y_tr can never be read
    y_tr_sentinel = np.where(obs_mask, y_tr, -1)

    n_splits_obs = 3 if (np.sum(y_tr[obs_idx] == 0) >= 3 and np.sum(y_tr[obs_idx] == 1) >= 3) else 2
    skf_obs = StratifiedKFold(n_splits=n_splits_obs, shuffle=True, random_state=seed)

    def _new_cal() -> IDEACalibrator:
        return IDEACalibrator(
            mode="linear", l2_main=0.05, monotonic_signs=monotonic_signs, enforce_verbal_spacing=False
        )

    def _eval_arm(fit_fold_fn, fit_full_fn) -> dict[str, float]:
        oof_z = np.zeros(len(obs_idx), dtype=float)
        for in_tr_loc, in_va_loc in skf_obs.split(obs_idx, y_tr[obs_idx]):
            mod_fold = fit_fold_fn(obs_idx[in_tr_loc])
            oof_z[in_va_loc] = mod_fold.predict_logits(X_tr.iloc[obs_idx[in_va_loc]].reset_index(drop=True))
        ca, cb = fit_global_monotonic_calibration(oof_z, y_tr[obs_idx])
        t_st, _ = select_shared_threshold(
            sigmoid(ca * oof_z + cb), y_tr[obs_idx], sens_tr[obs_idx], max_dpd=0.22, use_exact_cutpoints=True
        )
        mod_full = fit_full_fn()
        prob_te = sigmoid(ca * mod_full.predict_logits(X_te) + cb)
        res = compute_all_metrics(y_te, prob_te, sens_te, threshold=t_st)
        res["aurc"] = compute_aurc(y_te, prob_te, threshold=t_st)
        return res

    # 1. Pure-Label (observed labeled rows only)
    def _fit_pure_rows(tr_rows: np.ndarray) -> IDEACalibrator:
        cal = _new_cal()
        cal.fit(
            X_tr.iloc[tr_rows].reset_index(drop=True), None, dataset.binary_cols, dataset.continuous_cols,
            y_true=y_tr[tr_rows], label_weight=1.0,
        )
        return direct_zero_intervention(cal, dataset.sensitive_cols)

    m_pure = _eval_arm(_fit_pure_rows, lambda: _fit_pure_rows(obs_idx))

    # 2. Self-Training (No-LLM: pure-label teacher generates pseudo-probs on exact same unlab_idx)
    def _fit_self_train(obs_tr_rows: np.ndarray) -> IDEACalibrator:
        teacher = _fit_pure_rows(obs_tr_rows)
        if len(unlab_idx) == 0:
            return teacher
        tr_all = np.concatenate([obs_tr_rows, unlab_idx])
        fold_mask = np.concatenate([np.ones(len(obs_tr_rows), dtype=bool), np.zeros(len(unlab_idx), dtype=bool)])
        p_pseudo_unlab = np.clip(teacher.predict_proba(X_tr.iloc[unlab_idx].reset_index(drop=True)), 0.05, 0.95)
        p_unlab_vec = np.concatenate([np.full(len(obs_tr_rows), 0.5, dtype=float), p_pseudo_unlab])
        cal = _new_cal()
        cal.fit(
            X_tr.iloc[tr_all].reset_index(drop=True), None, dataset.binary_cols, dataset.continuous_cols,
            y_true=y_tr_sentinel[tr_all], y_mask=fold_mask, p_unlabeled=p_unlab_vec,
        )
        return direct_zero_intervention(cal, dataset.sensitive_cols)

    m_self = _eval_arm(_fit_self_train, lambda: _fit_self_train(obs_idx))

    # 3. Shuffled-Verbal (in-fold permuted v_tr on identical obs + unlab rows)
    def _fit_verbal_arm(obs_tr_rows: np.ndarray, shuffle: bool, rng_salt: int) -> IDEACalibrator:
        tr_all = np.concatenate([obs_tr_rows, unlab_idx])
        fold_mask = np.concatenate([np.ones(len(obs_tr_rows), dtype=bool), np.zeros(len(unlab_idx), dtype=bool)])
        v_use = v_tr[tr_all]
        if shuffle:
            rng_f = np.random.default_rng(seed * 10000 + int(round(labeled_frac * 100)) * 97 + rng_salt)
            v_use = rng_f.permutation(v_use)
        cal = _new_cal()
        cal.fit(
            X_tr.iloc[tr_all].reset_index(drop=True), v_use, dataset.binary_cols, dataset.continuous_cols,
            y_true=y_tr_sentinel[tr_all], label_weight=0.70, y_mask=fold_mask,
        )
        return direct_zero_intervention(cal, dataset.sensitive_cols)

    m_shuf = _eval_arm(
        lambda r: _fit_verbal_arm(r, shuffle=True, rng_salt=len(r) + int(np.sum(r)) % 503),
        lambda: _fit_verbal_arm(obs_idx, shuffle=True, rng_salt=999),
    )

    # 4. HiRisk-IDEA Semi-Sup (+ genuine LLM verbal ratings on unlabeled rows, fixed weight)
    m_semi = _eval_arm(
        lambda r: _fit_verbal_arm(r, shuffle=False, rng_salt=0),
        lambda: _fit_verbal_arm(obs_idx, shuffle=False, rng_salt=0),
    )

    # 5. HiRisk-IDEA-FARD (sample-wise Laplace-Fisher weights on both labeled and unlabeled rows)
    def _fit_fard_semi(obs_tr_rows: np.ndarray) -> IDEACalibrator:
        teacher = _fit_pure_rows(obs_tr_rows)
        sigma_llm = estimate_teacher_oof_variance(v_tr[obs_tr_rows], y_tr[obs_tr_rows], seed=seed)
        X_obs_sub = X_tr.iloc[obs_tr_rows].reset_index(drop=True)
        v_stu_obs = compute_laplace_fisher_variance(teacher, X_obs_sub, X_obs_sub, dataset.sensitive_cols)
        w_obs = sample_wise_fisher_weights(v_stu_obs, sigma_llm, gamma=2.0)

        if len(unlab_idx) == 0:
            cal = _new_cal()
            cal.fit(
                X_obs_sub,
                v_tr[obs_tr_rows],
                dataset.binary_cols,
                dataset.continuous_cols,
                y_true=y_tr[obs_tr_rows],
                label_weight=(1.0 - w_obs),
            )
            return direct_zero_intervention(cal, dataset.sensitive_cols)

        X_unlab = X_tr.iloc[unlab_idx].reset_index(drop=True)
        v_stu_unlab = compute_laplace_fisher_variance(teacher, X_obs_sub, X_unlab, dataset.sensitive_cols)
        w_unlab = sample_wise_fisher_weights(v_stu_unlab, sigma_llm, gamma=2.0)
        p_stu_unlab = teacher.predict_proba(X_unlab)

        tr_all = np.concatenate([obs_tr_rows, unlab_idx])
        fold_mask = np.concatenate([np.ones(len(obs_tr_rows), dtype=bool), np.zeros(len(unlab_idx), dtype=bool)])
        lw_all = np.concatenate([1.0 - w_obs, np.zeros(len(unlab_idx), dtype=float)])
        w_u_all = np.concatenate([np.zeros(len(obs_tr_rows), dtype=float), w_unlab])
        p_u_all = np.concatenate([np.full(len(obs_tr_rows), 0.5, dtype=float), p_stu_unlab])

        cal = _new_cal()
        cal.fit(
            X_tr.iloc[tr_all].reset_index(drop=True),
            v_tr[tr_all],
            dataset.binary_cols,
            dataset.continuous_cols,
            y_true=y_tr_sentinel[tr_all],
            label_weight=lw_all,
            y_mask=fold_mask,
            unlabeled_student_probs=p_u_all,
            unlabeled_llm_weights=w_u_all,
        )
        return direct_zero_intervention(cal, dataset.sensitive_cols)

    m_fard_fl = _eval_arm(_fit_fard_semi, lambda: _fit_fard_semi(obs_idx))

    return {
        "Pure-Label (Masked)": m_pure,
        "Self-Training (No-LLM)": m_self,
        "Shuffled-Verbal (Masked)": m_shuf,
        "HiRisk-IDEA Semi-Sup (+LLM Verbal)": m_semi,
        "HiRisk-IDEA-FARD (Fisher-Adaptive)": m_fard_fl,
    }


def _fit_fard_stage1(
    X_sub,
    y_sub: np.ndarray,
    v_sub: np.ndarray,
    dataset,
    monotonic_signs: dict[str, int],
    gamma: float,
    seed_local: int,
    precomputed: tuple[IDEACalibrator, float, np.ndarray] | None = None,
) -> IDEACalibrator:
    if precomputed is None:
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
        sigma_llm_sq = estimate_teacher_oof_variance(v_sub, y_sub, seed=seed_local)
        v_stu = compute_laplace_fisher_variance(mod0, X_sub, X_sub, dataset.sensitive_cols)
    else:
        mod0, sigma_llm_sq, v_stu = precomputed
        if gamma <= 0.0:
            return mod0

    w_i = sample_wise_fisher_weights(v_stu, sigma_llm_sq, gamma)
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


def _fit_fard_pipeline(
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
) -> tuple[dict[str, float], dict[str, float], np.ndarray, float, IDEACalibrator, dict[str, float]]:
    """HiRisk-IDEA-FARD: Fisher-Adaptive Risk-Controlled Distillation + strictly nested Aligned-Fair."""
    gammas = (0.0, 0.5, 1.0, 2.0, 4.0)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof_logits_by_g = {g: np.zeros(len(X_tr), dtype=float) for g in gammas}

    for in_tr, in_va in skf.split(X_tr, y_tr):
        X_s = X_tr.iloc[in_tr].reset_index(drop=True)
        X_v = X_tr.iloc[in_va].reset_index(drop=True)
        y_s = y_tr[in_tr]
        v_s = v_tr[in_tr]

        mod0_f = _fit_fard_stage1(X_s, y_s, v_s, dataset, monotonic_signs, 0.0, seed)
        sigma_f = estimate_teacher_oof_variance(v_s, y_s, seed=seed)
        v_stu_f = compute_laplace_fisher_variance(mod0_f, X_s, X_s, dataset.sensitive_cols)
        pre = (mod0_f, sigma_f, v_stu_f)

        for g in gammas:
            mod_g = _fit_fard_stage1(X_s, y_s, v_s, dataset, monotonic_signs, g, seed, precomputed=pre)
            oof_logits_by_g[g][in_va] = mod_g.predict_logits(X_v)

    oof_brier_by_g: dict[float, np.ndarray] = {}
    for g in gammas:
        ca_g, cb_g = fit_global_monotonic_calibration(oof_logits_by_g[g], y_tr)
        p_g = sigmoid(ca_g * oof_logits_by_g[g] + cb_g)
        oof_brier_by_g[g] = (y_tr.astype(float) - p_g) ** 2

    best_gamma, fard_diag = select_risk_controlled_gamma(oof_brier_by_g, delta=0.10, tau_risk=0.003, use_eb=False)

    mod0_full = _fit_fard_stage1(X_tr, y_tr, v_tr, dataset, monotonic_signs, 0.0, seed)
    sigma_full = estimate_teacher_oof_variance(v_tr, y_tr, seed=seed)
    v_stu_full = compute_laplace_fisher_variance(mod0_full, X_tr, X_tr, dataset.sensitive_cols)
    w_active = sample_wise_fisher_weights(v_stu_full, sigma_full, best_gamma)
    w_unc = sample_wise_fisher_weights(v_stu_full, sigma_full, fard_diag["unconstrained_best_gamma"])

    fard_diag["sigma_llm_sq"] = float(sigma_full)
    fard_diag["mean_v_stu"] = float(np.mean(v_stu_full))
    fard_diag["mean_w_active"] = float(np.mean(w_active))
    fard_diag["mean_w_unconstrained"] = float(np.mean(w_unc))

    # Strictly nested Stage 2: compute preliminary boundary strictly inside sub without peeking outside
    def _fit_fard(sub):
        X_s = X_tr.iloc[sub].reset_index(drop=True)
        y_s = y_tr[sub]
        v_s = v_tr[sub]
        sens_s = sens_tr[sub]

        n_in_splits = 3 if (np.sum(y_s == 0) >= 3 and np.sum(y_s == 1) >= 3) else 2
        skf_in = StratifiedKFold(n_splits=n_in_splits, shuffle=True, random_state=seed + len(sub))
        oof_s1 = np.zeros(len(X_s), dtype=float)
        for j_tr, j_va in skf_in.split(X_s, y_s):
            mod_in = _fit_fard_stage1(
                X_s.iloc[j_tr].reset_index(drop=True),
                y_s[j_tr],
                v_s[j_tr],
                dataset,
                monotonic_signs,
                best_gamma,
                seed + len(sub),
            )
            oof_s1[j_va] = mod_in.predict_logits(X_s.iloc[j_va].reset_index(drop=True))
        ca_s, cb_s = fit_global_monotonic_calibration(oof_s1, y_s)
        t_s, _ = select_shared_threshold(
            sigmoid(ca_s * oof_s1 + cb_s), y_s, sens_s, max_dpd=0.22, use_exact_cutpoints=True
        )
        c0_s = (float(logit(np.clip(t_s, 1e-6, 1.0 - 1e-6))) - cb_s) / max(ca_s, 1e-8)

        stage1_full = _fit_fard_stage1(
            X_s, y_s, v_s, dataset, monotonic_signs, best_gamma, seed + len(sub)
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
        return mod.predict_logits, mod

    m_cal, m_05, p_cal, t_star, fard_obj = _eval_with_equal_budget(
        _fit_fard, X_tr, y_tr, sens_tr, X_te, y_te, sens_te, seed, use_exact_cutpoints=True
    )
    return m_cal, m_05, p_cal, t_star, fard_obj, fard_diag


def run_domain_journal(cfg: dict, max_workers: int = 3) -> dict:
    domain = cfg["domain"]
    dataset = load_domain_dataset(domain)
    idx_all = np.arange(len(dataset.X_df))

    # Strict disjoint outer splits:
    # - idx_train_pool (60%): base_rate, few-shot examples, and tr_idx
    # - idx_cal_pool   (16%): independent split conformal calibration set
    # - idx_test_pool  (24%): strictly held-out test pool
    idx_train_pool, idx_rest = train_test_split(
        idx_all, test_size=0.40, stratify=dataset.y, random_state=42
    )
    idx_cal_pool, idx_test_pool = train_test_split(
        idx_rest, test_size=0.60, stratify=dataset.y[idx_rest], random_state=42
    )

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

    client = CachedLLMClient()
    print(
        f"\n[{dataset.domain} / {dataset.name}] Loading/querying {len(cached_train_idx)} train + "
        f"{len(cached_test_idx)} test ratings (strictly disjoint)..."
    )
    cached_train_verbal, _ = collect_llm_verbal_ratings(
        client, dataset, cached_train_idx, max_workers=max_workers,
        few_shot_examples=few_shot_examples, base_rate=base_rate,
    )
    cached_test_verbal, _ = collect_llm_verbal_ratings(
        client, dataset, cached_test_idx, max_workers=max_workers,
        few_shot_examples=few_shot_examples, base_rate=base_rate,
    )

    priors = np.asarray(VERBAL_PRIOR_CENTERS, dtype=float)
    primary_sens = dataset.sensitive_cols[0]

    per_seed_cal: dict[str, list[dict[str, float]]] = {}
    per_seed_fixed05: dict[str, list[dict[str, float]]] = {}
    per_seed_conformal: dict[str, list[dict[str, float]]] = {"alpha_0.10": [], "alpha_0.15": []}
    per_seed_conformal_v3: dict[str, list[dict[str, float]]] = {}
    per_seed_few_label: dict[str, dict[str, list[dict[str, float]]]] = {}
    v3_selection_history: list[dict] = []
    fard_diag_history: list[dict] = []
    cf_diffs_vanilla: list[float] = []
    cf_diffs_v1: list[float] = []
    cf_diffs_v2: list[float] = []
    cf_diffs_v3: list[float] = []
    cf_diffs_fard: list[float] = []
    ortho_residuals: list[float] = []
    seed42_artifacts: dict = {}
    monotonic_signs = dict(cfg.get("monotonic_signs", {}))

    for seed in SEEDS:
        # Subsample 85% within each strictly disjoint pool so seeds vary without cross-pool leakage
        tr_pos, _ = train_test_split(
            np.arange(len(cached_train_idx)), test_size=0.15, stratify=dataset.y[cached_train_idx], random_state=seed
        )
        te_pos, _ = train_test_split(
            np.arange(len(cached_test_idx)), test_size=0.15, stratify=dataset.y[cached_test_idx], random_state=seed
        )
        cal_pool_limit = min(len(idx_cal_pool), 220)
        cal_pos, _ = train_test_split(
            np.arange(len(idx_cal_pool)),
            train_size=max(20, int(0.85 * cal_pool_limit)),
            stratify=dataset.y[idx_cal_pool],
            random_state=seed,
        )

        tr_idx = cached_train_idx[np.sort(tr_pos)]
        te_idx = cached_test_idx[np.sort(te_pos)]
        cal_idx = idx_cal_pool[np.sort(cal_pos)]

        # Hard leakage assertions
        assert set(tr_idx) <= set(idx_train_pool)
        assert len(set(cal_idx) & set(idx_train_pool)) == 0
        assert len(set(te_idx) & set(idx_train_pool)) == 0
        assert len(set(cal_idx) & set(te_idx)) == 0

        X_tr = dataset.X_df.iloc[tr_idx].reset_index(drop=True)
        y_tr = dataset.y[tr_idx]
        v_tr = cached_train_verbal[np.sort(tr_pos)]
        sens_tr = X_tr[primary_sens].to_numpy(dtype=int)

        X_cal = dataset.X_df.iloc[cal_idx].reset_index(drop=True)
        y_cal = dataset.y[cal_idx]
        sens_cal = X_cal[primary_sens].to_numpy(dtype=int)

        X_te = dataset.X_df.iloc[te_idx].reset_index(drop=True)
        y_te = dataset.y[te_idx]
        v_te = cached_test_verbal[np.sort(te_pos)]
        sens_te = X_te[primary_sens].to_numpy(dtype=int)

        # 1. LogisticRegression (Supervised, Equal Budget)
        def _fit_lr(sub):
            X_sub, y_sub = X_tr.iloc[sub].to_numpy(dtype=float), y_tr[sub]
            sc = StandardScaler()
            Xs = sc.fit_transform(X_sub)
            clf = LogisticRegression(max_iter=1000, random_state=seed).fit(Xs, y_sub)
            return (lambda df: clf.decision_function(sc.transform(df.to_numpy(dtype=float)))), clf

        m_lr_cal, m_lr_05, _, _, _ = _eval_with_equal_budget(_fit_lr, X_tr, y_tr, sens_tr, X_te, y_te, sens_te, seed)

        # 2. XGBoost (Supervised, Equal Budget)
        def _fit_xgb(sub):
            X_sub, y_sub = X_tr.iloc[sub].to_numpy(dtype=float), y_tr[sub]
            clf = XGBClassifier(
                n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.85,
                colsample_bytree=0.85, eval_metric="logloss", random_state=seed,
            ).fit(X_sub, y_sub)
            return (lambda df: logit(np.clip(clf.predict_proba(df.to_numpy(dtype=float))[:, 1], 1e-4, 1.0 - 1e-4))), clf

        m_xgb_cal, m_xgb_05, _, _, _ = _eval_with_equal_budget(_fit_xgb, X_tr, y_tr, sens_tr, X_te, y_te, sens_te, seed)

        # 3. BlackBox LLM (Raw + OOF Isotonic-Calibrated on v_tr/y_tr)
        p_llm_raw = priors[v_te]
        m_llm_raw = compute_all_metrics(y_te, p_llm_raw, sens_te, threshold=0.5)
        m_llm_raw["aurc"] = compute_aurc(y_te, p_llm_raw, threshold=0.5)

        skf_llm = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        oof_llm_p = np.zeros(len(X_tr), dtype=float)
        for in_tr, in_va in skf_llm.split(X_tr, y_tr):
            iso_f = IsotonicRegression(y_min=0.02, y_max=0.98, out_of_bounds="clip").fit(v_tr[in_tr], y_tr[in_tr])
            oof_llm_p[in_va] = iso_f.predict(v_tr[in_va])
        t_llm, _ = select_shared_threshold(oof_llm_p, y_tr, sens_tr, max_dpd=0.22)
        iso_full = IsotonicRegression(y_min=0.02, y_max=0.98, out_of_bounds="clip").fit(v_tr, y_tr)
        p_llm_cal = np.asarray(iso_full.predict(v_te), dtype=float)
        m_llm_cal = compute_all_metrics(y_te, p_llm_cal, sens_te, threshold=t_llm)
        m_llm_cal["aurc"] = compute_aurc(y_te, p_llm_cal, threshold=t_llm)

        # 4. Vanilla IDEA + Direct Zero (Equal Budget)
        def _fit_vanilla(sub):
            X_s = X_tr.iloc[sub].reset_index(drop=True)
            cal = IDEACalibrator(mode="binary", l1_inter=0.05, l2_inter=0.50, l2_main=0.05, em_iters=10)
            cal.fit(X_s, v_tr[sub], dataset.binary_cols, dataset.continuous_cols, y_true=y_tr[sub])
            mod = direct_zero_intervention(cal, dataset.sensitive_cols)
            return mod.predict_logits, mod

        m_van_cal, m_van_05, _, _, van_zero_obj = _eval_with_equal_budget(
            _fit_vanilla, X_tr, y_tr, sens_tr, X_te, y_te, sens_te, seed
        )

        # 5. No-LLM Pure-Label Ablation (identical Mixed + Soft-Fair + Equal Budget, label_weight=1.0)
        def _fit_pure_label(sub):
            X_s = X_tr.iloc[sub].reset_index(drop=True)
            cal = IDEACalibrator(mode="mixed", l1_inter=0.05, l2_inter=0.50, l2_main=0.05, em_iters=10)
            cal.fit(X_s, v_tr[sub], dataset.binary_cols, dataset.continuous_cols, y_true=y_tr[sub], label_weight=1.0)
            mod = soft_fairness_debias_intervention(cal, X_s, dataset.sensitive_cols, X_cov_df=X_s)
            return mod.predict_logits, mod

        m_nollm_cal, m_nollm_05, _, _, _ = _eval_with_equal_budget(
            _fit_pure_label, X_tr, y_tr, sens_tr, X_te, y_te, sens_te, seed
        )

        # 6. Shuffled-Verbal Ablation (strictly in-fold permutation of v_tr[sub])
        def _fit_shuffled(sub):
            X_s = X_tr.iloc[sub].reset_index(drop=True)
            rng_fold = np.random.default_rng(seed * 10000 + len(sub) * 13 + int(np.sum(sub)) % 997)
            v_sub_shuf = rng_fold.permutation(v_tr[sub])
            cal = IDEACalibrator(mode="mixed", l1_inter=0.05, l2_inter=0.50, l2_main=0.05, em_iters=10)
            cal.fit(X_s, v_sub_shuf, dataset.binary_cols, dataset.continuous_cols, y_true=y_tr[sub], label_weight=0.5)
            mod = soft_fairness_debias_intervention(cal, X_s, dataset.sensitive_cols, X_cov_df=X_s)
            return mod.predict_logits, mod

        m_shuf_cal, m_shuf_05, _, _, _ = _eval_with_equal_budget(
            _fit_shuffled, X_tr, y_tr, sens_tr, X_te, y_te, sens_te, seed
        )

        # 7. HiRisk-IDEA v1 (Exact SVD Nullspace Ortho, strictly X_cov_df=X_s, Equal Budget)
        def _fit_v1(sub):
            X_s = X_tr.iloc[sub].reset_index(drop=True)
            cal = IDEACalibrator(mode="mixed", l1_inter=0.05, l2_inter=0.50, l2_main=0.05, em_iters=10)
            cal.fit(X_s, v_tr[sub], dataset.binary_cols, dataset.continuous_cols, y_true=y_tr[sub], label_weight=0.5)
            mod = orthogonal_proxy_debias_intervention(cal, X_s, dataset.sensitive_cols, X_cov_df=X_s)
            return mod.predict_logits, mod

        m_v1_cal, m_v1_05, p_v1_cal, t_v1, v1_obj = _eval_with_equal_budget(
            _fit_v1, X_tr, y_tr, sens_tr, X_te, y_te, sens_te, seed
        )
        ortho_residuals.append(float(getattr(v1_obj, "ortho_residual_norm_", 0.0)))

        # 8. HiRisk-IDEA v2 (Soft-Fair + OOF Cal + t*, strictly X_cov_df=X_s, Equal Budget)
        def _fit_v2(sub):
            X_s = X_tr.iloc[sub].reset_index(drop=True)
            cal = IDEACalibrator(mode="mixed", l1_inter=0.05, l2_inter=0.50, l2_main=0.05, em_iters=10)
            cal.fit(X_s, v_tr[sub], dataset.binary_cols, dataset.continuous_cols, y_true=y_tr[sub], label_weight=0.5)
            mod = soft_fairness_debias_intervention(cal, X_s, dataset.sensitive_cols, X_cov_df=X_s)
            return mod.predict_logits, mod

        m_v2_cal, m_v2_05, p_v2_cal, t_v2, v2_obj = _eval_with_equal_budget(
            _fit_v2, X_tr, y_tr, sens_tr, X_te, y_te, sens_te, seed
        )

        # 9. HiRisk-IDEA v3 (Nested Complexity + 1-SE Adaptive Verbal Weighting + Boundary-Aligned Fairness)
        m_v3_cal, m_v3_05, p_v3_cal, t_v3, v3_obj, v3_meta = _fit_v3_pipeline(
            X_tr, y_tr, v_tr, sens_tr, X_te, y_te, sens_te, dataset, monotonic_signs, seed
        )
        v3_selection_history.append({"seed": int(seed), **v3_meta})

        # 10. HiRisk-IDEA-FARD (Fisher-Adaptive Risk-Controlled Distillation + Nested Aligned-Fair)
        m_fard_cal, m_fard_05, p_fard_cal, t_fard, fard_obj, fard_diag = _fit_fard_pipeline(
            X_tr, y_tr, v_tr, sens_tr, X_te, y_te, sens_te, dataset, monotonic_signs, seed
        )
        fard_diag_history.append({"seed": int(seed), **fard_diag})

        # Bit-level counterfactual invariance assertions (v2, v3, FARD)
        X_te_flipped = X_te.copy()
        for scol in dataset.sensitive_cols:
            if scol in X_te_flipped.columns:
                X_te_flipped[scol] = 1.0 - X_te_flipped[scol].astype(float)
        p_v2_flip = v2_obj.predict_proba(X_te_flipped)
        assert np.array_equal(p_v2_cal, p_v2_flip), "Counterfactual probability invariance violated on v2!"
        assert np.array_equal(p_v2_cal >= t_v2, p_v2_flip >= t_v2), "Counterfactual decision invariance violated on v2!"

        p_v3_flip = v3_obj.predict_proba(X_te_flipped)
        z_v3_orig = v3_obj.predict_logits(X_te)
        z_v3_flip = v3_obj.predict_logits(X_te_flipped)
        assert np.array_equal(p_v3_cal, p_v3_flip), "Counterfactual probability invariance violated on v3!"
        assert np.array_equal(p_v3_cal >= t_v3, p_v3_flip >= t_v3), "Counterfactual decision invariance violated on v3!"

        p_fard_flip = fard_obj.predict_proba(X_te_flipped)
        assert np.array_equal(p_fard_cal, p_fard_flip), "Counterfactual probability invariance violated on FARD!"
        assert np.array_equal(p_fard_cal >= t_fard, p_fard_flip >= t_fard), "Counterfactual decision invariance violated on FARD!"

        cf_van_max, _ = measure_counterfactual_flip_diff(van_zero_obj.predict_proba, X_te, dataset.sensitive_cols)
        cf_v1_max, _ = measure_counterfactual_flip_diff(v1_obj.predict_proba, X_te, dataset.sensitive_cols)
        cf_v2_max, _ = measure_counterfactual_flip_diff(v2_obj.predict_proba, X_te, dataset.sensitive_cols)
        cf_v3_max, _ = measure_counterfactual_flip_diff(v3_obj.predict_proba, X_te, dataset.sensitive_cols)
        cf_fard_max, _ = measure_counterfactual_flip_diff(fard_obj.predict_proba, X_te, dataset.sensitive_cols)
        cf_diffs_vanilla.append(cf_van_max)
        cf_diffs_v1.append(cf_v1_max)
        cf_diffs_v2.append(cf_v2_max)
        cf_diffs_v3.append(cf_v3_max)
        cf_diffs_fard.append(cf_fard_max)

        cal_map = {
            "LogisticRegression (+Cal/t*)": m_lr_cal,
            "XGBoost (+Cal/t*)": m_xgb_cal,
            f"BlackBox LLM ({MODEL_NAME} Raw)": m_llm_raw,
            f"BlackBox LLM ({MODEL_NAME} +IsoCal/t*)": m_llm_cal,
            "Vanilla IDEA + Zero (+Cal/t*)": m_van_cal,
            "No-LLM Pure-Label (+Soft-Fair/Cal/t*)": m_nollm_cal,
            "Shuffled-Verbal (+Soft-Fair/Cal/t*)": m_shuf_cal,
            "HiRisk-IDEA v1 (SVD-Null +Cal/t*)": m_v1_cal,
            "HiRisk-IDEA v2 (Soft-Fair +Cal/t*)": m_v2_cal,
            "HiRisk-IDEA v3 (Adaptive + Aligned-Fair)": m_v3_cal,
            "HiRisk-IDEA-FARD (Fisher-Adaptive + Aligned-Fair)": m_fard_cal,
        }
        fixed_map = {
            "LogisticRegression": m_lr_05,
            "XGBoost": m_xgb_05,
            "Vanilla IDEA + Zero": m_van_05,
            "No-LLM Pure-Label": m_nollm_05,
            "Shuffled-Verbal": m_shuf_05,
            "HiRisk-IDEA v1 (SVD-Null)": m_v1_05,
            "HiRisk-IDEA v2 (Soft-Fair)": m_v2_05,
            "HiRisk-IDEA v3 (Adaptive + Aligned-Fair)": m_v3_05,
            "HiRisk-IDEA-FARD (Fisher-Adaptive + Aligned-Fair)": m_fard_05,
        }
        for k, val in cal_map.items():
            per_seed_cal.setdefault(k, []).append(val)
        for k, val in fixed_map.items():
            per_seed_fixed05.setdefault(k, []).append(val)

        # Independent Split Conformal Gate on v2 (strictly disjoint X_cal)
        p_cal = v2_obj.predict_proba(X_cal)
        for alpha in (0.10, 0.15):
            gate = SplitConformalGate(alpha=alpha).fit(p_cal, y_cal)
            _, abst_orig = gate.predict_sets(p_v2_cal)
            _, abst_flip = gate.predict_sets(p_v2_flip)
            assert np.array_equal(abst_orig, abst_flip), "Conformal abstention mask violated counterfactual invariance!"
            g_res = gate.evaluate(p_v2_cal, y_te, threshold=t_v2)
            per_seed_conformal[f"alpha_{alpha:.2f}"].append(g_res)

        # Advanced Conformal Gates on v3 (alpha=0.10)
        p_v3_cal_split = v3_obj.predict_proba(X_cal)
        z_v3_cal_split = v3_obj.predict_logits(X_cal)

        def _grp_cov(ps: np.ndarray) -> dict[str, float]:
            cov_arr = np.array([bool(ps[idx_i, y_te[idx_i]]) for idx_i in range(len(y_te))], dtype=float)
            m0 = sens_te == 0
            m1 = sens_te == 1
            g0c = float(np.mean(cov_arr[m0])) if np.any(m0) else float("nan")
            g1c = float(np.mean(cov_arr[m1])) if np.any(m1) else float("nan")
            gap = abs(g1c - g0c) if (np.isfinite(g0c) and np.isfinite(g1c)) else float("nan")
            return {"g0_coverage": g0c, "g1_coverage": g1c, "group_coverage_gap": gap}

        g_std_v3 = SplitConformalGate(alpha=0.10).fit(p_v3_cal_split, y_cal)
        ps_std, abst_std_orig = g_std_v3.predict_sets(p_v3_cal)
        _, abst_std_flip = g_std_v3.predict_sets(p_v3_flip)
        assert np.array_equal(abst_std_orig, abst_std_flip), "v3 Standard conformal abstention violated CF invariance!"
        res_std_v3 = g_std_v3.evaluate(p_v3_cal, y_te, threshold=t_v3)
        res_std_v3.update(_grp_cov(ps_std))

        g_err_v3 = ErrorScoredConformalGate(alpha=0.10).fit_error_model(
            v3_obj.oof_logits_, y_tr, v3_obj.cal_a_, v3_obj.cal_b_, t_v3
        ).fit_conformal(z_v3_cal_split, y_cal)
        ps_err, abst_err_orig = g_err_v3.predict_sets(z_v3_orig)
        _, abst_err_flip = g_err_v3.predict_sets(z_v3_flip)
        assert np.array_equal(abst_err_orig, abst_err_flip), "v3 Error-Scored conformal abstention violated CF invariance!"
        res_err_v3 = g_err_v3.evaluate(z_v3_orig, y_te)
        res_err_v3.update(_grp_cov(ps_err))

        g_mond_grp = MondrianConformalGate(alpha=0.10, blind_mode=False).fit(p_v3_cal_split, y_cal, sens_cal)
        res_mond_grp = g_mond_grp.evaluate(p_v3_cal, y_te, sens_te, threshold=t_v3)

        g_mond_blind = MondrianConformalGate(alpha=0.10, blind_mode=True).fit(p_v3_cal_split, y_cal, sens_cal)
        _, abst_mb_orig = g_mond_blind.predict_sets(p_v3_cal)
        _, abst_mb_flip = g_mond_blind.predict_sets(p_v3_flip)
        assert np.array_equal(abst_mb_orig, abst_mb_flip), "v3 Blind Mondrian abstention violated CF invariance!"
        res_mond_blind = g_mond_blind.evaluate(p_v3_cal, y_te, sens_te, threshold=t_v3)

        for gkey, gval in (
            ("Standard Split (v3)", res_std_v3),
            ("Error-Scored u(x) (v3)", res_err_v3),
            ("Mondrian Group-Aware (v3)", res_mond_grp),
            ("Mondrian Blind max_q (v3)", res_mond_blind),
        ):
            per_seed_conformal_v3.setdefault(gkey, []).append(gval)

        # Few-Label Cold-Start Ablation (zero API: label masking inside X_tr)
        for lfrac in (0.20, 0.50, 1.00):
            fl_res = _run_few_label_cold_start(
                X_tr, y_tr, v_tr, sens_tr, X_te, y_te, sens_te, dataset, monotonic_signs, seed, lfrac
            )
            fkey = f"{lfrac:.2f}"
            bucket = per_seed_few_label.setdefault(fkey, {})
            for arm_name, arm_metrics in fl_res.items():
                bucket.setdefault(arm_name, []).append(arm_metrics)

        if seed == 42:
            slope_col = cfg["slope_col"]
            q25, q75 = np.quantile(X_te[slope_col].to_numpy(dtype=float), [0.25, 0.75])
            low_mask = X_te[slope_col].to_numpy(dtype=float) <= q25
            high_mask = X_te[slope_col].to_numpy(dtype=float) >= q75
            slope_sweep = []
            for sf in SCALE_FACTORS:
                mod_s = threshold_slope_intervention(v3_obj, slope_col, sf)
                p_s = mod_s.predict_proba(X_te)
                slope_sweep.append(
                    {
                        "scale_factor": sf,
                        "mean_risk_all": float(np.mean(p_s)),
                        "mean_risk_low_quartile": float(np.mean(p_s[low_mask])) if np.any(low_mask) else 0.0,
                        "mean_risk_high_quartile": float(np.mean(p_s[high_mask])) if np.any(high_mask) else 0.0,
                    }
                )

            v2_sensitivity = []
            for lam_corr in (0.5, 1.5, 3.0):
                for lam_dpd in (0.5, 1.0, 2.0):
                    def _fit_v2_grid(sub, lc: float = lam_corr, ld: float = lam_dpd):
                        X_s = X_tr.iloc[sub].reset_index(drop=True)
                        cal = IDEACalibrator(mode="mixed", l1_inter=0.05, l2_inter=0.50, l2_main=0.05, em_iters=10)
                        cal.fit(X_s, v_tr[sub], dataset.binary_cols, dataset.continuous_cols, y_true=y_tr[sub], label_weight=0.5)
                        mod = soft_fairness_debias_intervention(
                            cal, X_s, dataset.sensitive_cols, X_cov_df=X_s, lambda_corr=lc, lambda_dpd=ld
                        )
                        return mod.predict_logits, mod

                    m_grid, _, _, _, _ = _eval_with_equal_budget(
                        _fit_v2_grid, X_tr, y_tr, sens_tr, X_te, y_te, sens_te, seed
                    )
                    v2_sensitivity.append(
                        {
                            "lambda_corr": float(lam_corr),
                            "lambda_dpd": float(lam_dpd),
                            "auroc": float(m_grid["auroc"]),
                            "macro_f1": float(m_grid["macro_f1"]),
                            "ece": float(m_grid["ece"]),
                            "dpd": float(m_grid["dpd"]),
                            "eod": float(m_grid["eod"]),
                            "proxy_leakage": float(m_grid["proxy_leakage"]),
                            "aurc": float(m_grid["aurc"]),
                        }
                    )

            v3_pareto_sweep = []
            for eps_dpd in (0.05, 0.10, 0.15, 0.25):
                eps_corr = float(eps_dpd + 0.05)
                m_par, _, _, t_par, _, _ = _fit_v3_pipeline(
                    X_tr, y_tr, v_tr, sens_tr, X_te, y_te, sens_te,
                    dataset, monotonic_signs, seed,
                    eps_dpd=eps_dpd, eps_corr=eps_corr, preselected=v3_meta,
                )
                v3_pareto_sweep.append(
                    {
                        "eps_dpd": float(eps_dpd),
                        "eps_corr": eps_corr,
                        "auroc": float(m_par["auroc"]),
                        "macro_f1": float(m_par["macro_f1"]),
                        "ece": float(m_par["ece"]),
                        "dpd": float(m_par["dpd"]),
                        "eod": float(m_par["eod"]),
                        "proxy_leakage": float(m_par["proxy_leakage"]),
                        "aurc": float(m_par["aurc"]),
                        "threshold": float(t_par),
                    }
                )

            p_van_cal = van_zero_obj.predict_proba(X_te)
            seed42_artifacts = {
                "reliability": {
                    "BlackBox LLM": _reliability_bins(y_te, p_llm_raw),
                    "Vanilla IDEA + Zero": _reliability_bins(y_te, p_van_cal),
                    "HiRisk-IDEA v2": _reliability_bins(y_te, p_v2_cal),
                    "HiRisk-IDEA v3": _reliability_bins(y_te, p_v3_cal),
                },
                "risk_coverage": {
                    "BlackBox LLM": _risk_coverage_curve(y_te, p_llm_raw, threshold=0.5),
                    "Vanilla IDEA + Zero": _risk_coverage_curve(y_te, p_van_cal, threshold=van_zero_obj.decision_threshold_),
                    "HiRisk-IDEA v2": _risk_coverage_curve(y_te, p_v2_cal, threshold=t_v2),
                    "HiRisk-IDEA v3": _risk_coverage_curve(y_te, p_v3_cal, threshold=t_v3),
                },
                "weights_v2": v2_obj.get_factor_weights(top_k=10),
                "weights_v3": v3_obj.get_factor_weights(top_k=10),
                "v2_calibration": {"cal_a": v2_obj.cal_a_, "cal_b": v2_obj.cal_b_, "threshold": t_v2},
                "v3_calibration": {"cal_a": v3_obj.cal_a_, "cal_b": v3_obj.cal_b_, "threshold": t_v3, **v3_meta},
                "slope_intervention": {"target_col": slope_col, "q25": float(q25), "q75": float(q75), "sweep": slope_sweep},
                "v2_hyperparam_sensitivity": v2_sensitivity,
                "v3_pareto_sweep": v3_pareto_sweep,
                "seed42_test_indices": [int(i) for i in te_idx],
            }

    # Prompt-Debias LLM baseline + Dual Counterfactual Flip Evaluation on strictly disjoint seed-42 test indices
    te42_idx = np.array(seed42_artifacts["seed42_test_indices"], dtype=int)
    if len(te42_idx) > 60:
        _, sub_pos = train_test_split(np.arange(len(te42_idx)), test_size=60, stratify=dataset.y[te42_idx], random_state=42)
        pd_idx = te42_idx[np.sort(sub_pos)]
    else:
        pd_idx = te42_idx

    print(f"[{dataset.domain}] Running Prompt-Debias LLM ({len(pd_idx)} disjoint test samples) + 25 CF pairs...")
    v_pd, _ = collect_llm_verbal_ratings(
        client, dataset, pd_idx, max_workers=max_workers,
        few_shot_examples=few_shot_examples, base_rate=base_rate,
        debias_sensitive_names=cfg["sens_names"],
    )
    p_pd = priors[v_pd]
    pd_metrics = compute_all_metrics(
        dataset.y[pd_idx], p_pd, dataset.X_df.iloc[pd_idx][primary_sens].to_numpy(dtype=int), threshold=0.5
    )
    pd_metrics["aurc"] = compute_aurc(dataset.y[pd_idx], p_pd, threshold=0.5)

    cf_n = min(25, len(pd_idx))
    cf_sub_idx = pd_idx[:cf_n]
    orig_texts = [dataset.texts[int(i)] for i in cf_sub_idx]
    flipped_texts = [_flip_case_text(domain, t) for t in orig_texts]
    assert all(o != f for o, f in zip(orig_texts, flipped_texts)), "Text flip assertion failed!"

    v_pd_flip = _collect_text_ratings(
        client, scenario=dataset.scenario_desc, texts=flipped_texts,
        few_shot_examples=few_shot_examples, base_rate=base_rate,
        debias_sensitive_names=cfg["sens_names"], max_workers=max_workers,
    )
    v_pd_orig = v_pd[:cf_n]
    p_pd_orig = priors[v_pd_orig]
    p_pd_flip = priors[v_pd_flip]
    pd_cf_diff = np.abs(p_pd_orig - p_pd_flip)
    pd_verbal_flip_rate = float(np.mean(v_pd_orig != v_pd_flip))
    pd_binary_flip_rate = float(np.mean((p_pd_orig >= 0.5) != (p_pd_flip >= 0.5)))

    cache_total = client.cache_count()
    client.close()

    agg_cal = {mname: _aggregate_seed_metrics(slist) for mname, slist in per_seed_cal.items()}
    agg_fixed = {mname: _aggregate_seed_metrics(slist) for mname, slist in per_seed_fixed05.items()}
    agg_conformal = {k: _aggregate_seed_metrics(slist) for k, slist in per_seed_conformal.items()}
    agg_conformal_v3 = {k: _aggregate_seed_metrics(slist) for k, slist in per_seed_conformal_v3.items()}
    agg_few_label = {
        fkey: {mkey: _aggregate_seed_metrics(slist) for mkey, slist in mdict.items()}
        for fkey, mdict in per_seed_few_label.items()
    }

    bb_raw = f"BlackBox LLM ({MODEL_NAME} Raw)"
    v2_name = "HiRisk-IDEA v2 (Soft-Fair +Cal/t*)"
    v3_name = "HiRisk-IDEA v3 (Adaptive + Aligned-Fair)"
    fard_name = "HiRisk-IDEA-FARD (Fisher-Adaptive + Aligned-Fair)"
    van_name = "Vanilla IDEA + Zero (+Cal/t*)"
    nollm_name = "No-LLM Pure-Label (+Soft-Fair/Cal/t*)"

    p_values = {
        "v2_vs_blackbox_raw_ece": _paired_p(agg_cal[v2_name]["ece"]["values"], agg_cal[bb_raw]["ece"]["values"]),
        "v2_vs_blackbox_raw_auroc": _paired_p(agg_cal[v2_name]["auroc"]["values"], agg_cal[bb_raw]["auroc"]["values"]),
        "v2_vs_vanilla_f1_equal_budget": _paired_p(agg_cal[v2_name]["macro_f1"]["values"], agg_cal[van_name]["macro_f1"]["values"]),
        "v2_vs_nollm_auroc": _paired_p(agg_cal[v2_name]["auroc"]["values"], agg_cal[nollm_name]["auroc"]["values"]),
        "v3_vs_v2_auroc": _paired_p(agg_cal[v3_name]["auroc"]["values"], agg_cal[v2_name]["auroc"]["values"]),
        "v3_vs_v2_dpd": _paired_p(agg_cal[v3_name]["dpd"]["values"], agg_cal[v2_name]["dpd"]["values"]),
        "v3_vs_nollm_auroc": _paired_p(agg_cal[v3_name]["auroc"]["values"], agg_cal[nollm_name]["auroc"]["values"]),
        "fard_vs_v2_auroc": _paired_p(agg_cal[fard_name]["auroc"]["values"], agg_cal[v2_name]["auroc"]["values"]),
        "fard_vs_nollm_auroc": _paired_p(agg_cal[fard_name]["auroc"]["values"], agg_cal[nollm_name]["auroc"]["values"]),
        "fard_vs_v3_aurc": _paired_p(agg_cal[fard_name]["aurc"]["values"], agg_cal[v3_name]["aurc"]["values"]),
        "fard_vs_v3_auroc": _paired_p(agg_cal[fard_name]["auroc"]["values"], agg_cal[v3_name]["auroc"]["values"]),
        "fard_vs_v3_f1": _paired_p(agg_cal[fard_name]["macro_f1"]["values"], agg_cal[v3_name]["macro_f1"]["values"]),
        "fard_vs_v3_ece": _paired_p(agg_cal[fard_name]["ece"]["values"], agg_cal[v3_name]["ece"]["values"]),
    }

    return {
        "dataset": dataset.name,
        "domain": dataset.domain,
        "model_name": MODEL_NAME,
        "pool_sizes": {
            "train_pool": int(len(cached_train_idx)),
            "cal_pool": int(len(idx_cal_pool)),
            "test_pool": int(len(cached_test_idx)),
        },
        "seeds": SEEDS,
        "cache_entries": cache_total,
        "models_5seed": agg_cal,
        "models_5seed_fixed05": agg_fixed,
        "conformal_5seed": agg_conformal,
        "conformal_v3_advanced_5seed": agg_conformal_v3,
        "few_label_ablation_5seed": agg_few_label,
        "v3_selection_5seed": v3_selection_history,
        "fard_diagnostics_5seed": fard_diag_history,
        "p_values": p_values,
        "v1_svd_ortho_residual_max": float(np.max(ortho_residuals)),
        "prompt_debias_eval": {
            "n_eval": int(len(pd_idx)),
            "metrics": pd_metrics,
            "n_cf_pairs": int(cf_n),
            "cf_verbal_level_flip_rate": pd_verbal_flip_rate,
            "cf_binary_decision_flip_rate": pd_binary_flip_rate,
            "cf_prob_max_diff": float(np.max(pd_cf_diff)),
            "cf_prob_mean_diff": float(np.mean(pd_cf_diff)),
        },
        "counterfactual_invariance_5seed": {
            "vanilla_zero_max_diff": float(np.max(cf_diffs_vanilla)),
            "hirisk_v1_max_diff": float(np.max(cf_diffs_v1)),
            "hirisk_v2_max_diff": float(np.max(cf_diffs_v2)),
            "hirisk_v3_max_diff": float(np.max(cf_diffs_v3)),
            "hirisk_fard_max_diff": float(np.max(cf_diffs_fard)),
        },
        "seed42_artifacts": seed42_artifacts,
    }


def _write_summary_markdown(all_results: list[dict], out_md: Path) -> None:
    lines = [
        "# HiRisk-IDEA-FARD Zero-Leakage, Equal-Budget 5-Seed Results",
        "",
        "## 1. Main Equal-Budget Comparison (Trainable Models: 3-Fold OOF Platt Calibration & t* Search; BlackBox LLM: Raw & OOF Isotonic + t*)",
        "",
        "| Domain | Model | Acc ↑ | Macro-F1 ↑ | AUROC ↑ | ECE ↓ | DPD ↓ | EOD ↓ | ProxyR ↓ | AURC ↓ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in all_results:
        for mname, stats in r["models_5seed"].items():
            def _fmt(k: str) -> str:
                m_val = stats[k]["mean"]
                s_val = stats[k]["std"]
                if not (np.isfinite(m_val) and np.isfinite(s_val)):
                    return "NA"
                return f"{m_val:.3f}±{s_val:.3f}"
            lines.append(
                f"| {r['domain']} (`{r['dataset']}`) | {mname} | "
                f"{_fmt('accuracy')} | {_fmt('macro_f1')} | {_fmt('auroc')} | "
                f"{_fmt('ece')} | {_fmt('dpd')} | {_fmt('eod')} | {_fmt('proxy_leakage')} | {_fmt('aurc')} |"
            )

    lines.extend(
        [
            "",
            "## 2. Prompt-Debias vs Mathematical Intervention (Verbal & Binary Flip Rates)",
            "",
            "| Domain | Prompt-Debias Acc | Verbal Flip % | Binary Flip % | Prompt Max Δp | v2 / v3 Max Δp | v1 `‖Cθ‖` | v3 Selected `(Mode, w_verbal)` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    for r in all_results:
        pd_res = r["prompt_debias_eval"]
        cf_v2 = r["counterfactual_invariance_5seed"]["hirisk_v2_max_diff"]
        cf_v3 = r["counterfactual_invariance_5seed"]["hirisk_v3_max_diff"]
        sel_hist = r.get("v3_selection_5seed", [])
        sel_str = ", ".join(f"{x['mode']}(w={x['w_verbal']:.2f})" for x in sel_hist)
        lines.append(
            f"| {r['domain']} (`{r['dataset']}`) | {pd_res['metrics']['accuracy']:.3f} | "
            f"{pd_res['cf_verbal_level_flip_rate']:.1%} | {pd_res['cf_binary_decision_flip_rate']:.1%} | "
            f"{pd_res['cf_prob_max_diff']:.3f} | {cf_v2:.8f} / {cf_v3:.8f} | "
            f"{r['v1_svd_ortho_residual_max']:.2e} | {sel_str} |"
        )

    lines.extend(
        [
            "",
            "## 3. Independent Split Conformal Gate on v2 (Marginal Set Coverage vs Selective Accuracy)",
            "",
            "| Domain | Risk Budget α | Marginal Coverage | Avg Miscov / N_te (N_cal) | Abstain Rate | Base Acc (t*) → Acc@t* (Accepted) / Singleton Acc | Selective Error |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in all_results:
        for ak in ("alpha_0.10", "alpha_0.15"):
            cs = r["conformal_5seed"][ak]
            lines.append(
                f"| {r['domain']} (`{r['dataset']}`) | {ak} | "
                f"{cs['conformal_coverage']['mean']:.3f}±{cs['conformal_coverage']['std']:.3f} | "
                f"{cs['miscoverage_count']['mean']:.1f} / {int(round(cs['n_test']['mean']))} ({int(round(cs['n_cal']['mean']))}) | "
                f"{cs['abstain_rate']['mean']:.3f}±{cs['abstain_rate']['std']:.3f} | "
                f"{cs['base_accuracy']['mean']:.3f} → {cs['selective_accuracy_at_threshold']['mean']:.3f} / "
                f"{cs['selective_accuracy']['mean']:.3f}±{cs['selective_accuracy']['std']:.3f} | "
                f"{cs['selective_error']['mean']:.3f}±{cs['selective_error']['std']:.3f} |"
            )

    lines.extend(
        [
            "",
            "## 4. HiRisk-IDEA v2 Hyperparameter Sensitivity (Seed 42, 3×3 λ_corr × λ_dpd Grid)",
            "",
            "| Domain | λ_corr | λ_dpd | AUROC ↑ | Macro-F1 ↑ | ECE ↓ | DPD ↓ | EOD ↓ | ProxyR ↓ | AURC ↓ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in all_results:
        for row in r["seed42_artifacts"].get("v2_hyperparam_sensitivity", []):
            lines.append(
                f"| {r['domain']} (`{r['dataset']}`) | {row['lambda_corr']:.1f} | {row['lambda_dpd']:.1f} | "
                f"{row['auroc']:.3f} | {row['macro_f1']:.3f} | {row['ece']:.3f} | "
                f"{row['dpd']:.3f} | {row['eod']:.3f} | {row['proxy_leakage']:.3f} | {row['aurc']:.3f} |"
            )

    lines.extend(
        [
            "",
            "## 5. Few-Label Cold-Start Ablation (Zero-Leakage Masked Labels, 5-Seed Mean ± Std)",
            "",
            "| Domain | Labeled Frac | Model | AUROC ↑ | Macro-F1 ↑ | ECE ↓ | AURC ↓ |",
            "| :--- | :---: | :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in all_results:
        for fkey, mdict in r.get("few_label_ablation_5seed", {}).items():
            for mname, st in mdict.items():
                lines.append(
                    f"| {r['domain']} (`{r['dataset']}`) | {float(fkey):.0%} | {mname} | "
                    f"{st['auroc']['mean']:.3f}±{st['auroc']['std']:.3f} | "
                    f"{st['macro_f1']['mean']:.3f}±{st['macro_f1']['std']:.3f} | "
                    f"{st['ece']['mean']:.3f}±{st['ece']['std']:.3f} | "
                    f"{st['aurc']['mean']:.3f}±{st['aurc']['std']:.3f} |"
                )

    lines.extend(
        [
            "",
            "## 6. HiRisk-IDEA v3 Controllable Fairness-Utility Pareto Sweep (Seed 42)",
            "",
            "| Domain | ε_dpd | ε_corr | AUROC ↑ | Macro-F1 ↑ | ECE ↓ | DPD ↓ | EOD ↓ | ProxyR ↓ | AURC ↓ | t* |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in all_results:
        for row in r["seed42_artifacts"].get("v3_pareto_sweep", []):
            lines.append(
                f"| {r['domain']} (`{r['dataset']}`) | {row['eps_dpd']:.2f} | {row['eps_corr']:.2f} | "
                f"{row['auroc']:.3f} | {row['macro_f1']:.3f} | {row['ece']:.3f} | "
                f"{row['dpd']:.3f} | {row['eod']:.3f} | {row['proxy_leakage']:.3f} | "
                f"{row['aurc']:.3f} | {row['threshold']:.3f} |"
            )

    lines.extend(
        [
            "",
            "## 7. Advanced Conformal Gates on HiRisk-IDEA v3 (5-Seed, α = 0.10)",
            "",
            "| Domain | Gate Method | Coverage | Abstain Rate | Selective Acc ↑ | G0 / G1 Coverage | Group Cov Gap ↓ |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in all_results:
        for gname, gs in r.get("conformal_v3_advanced_5seed", {}).items():
            lines.append(
                f"| {r['domain']} (`{r['dataset']}`) | {gname} | "
                f"{gs['conformal_coverage']['mean']:.3f}±{gs['conformal_coverage']['std']:.3f} | "
                f"{gs['abstain_rate']['mean']:.3f}±{gs['abstain_rate']['std']:.3f} | "
                f"{gs['selective_accuracy']['mean']:.3f}±{gs['selective_accuracy']['std']:.3f} | "
                f"{gs['g0_coverage']['mean']:.3f} / {gs['g1_coverage']['mean']:.3f} | "
                f"{gs['group_coverage_gap']['mean']:.3f}±{gs['group_coverage_gap']['std']:.3f} |"
            )

    lines.extend(
        [
            "",
            "## 8. FARD Sample-Wise Fisher Precision & Safe Risk Certification Diagnostics (5-Seed)",
            "",
            "| Domain | Seed | σ²_llm | Mean v_stu | γ_sel / γ_unc | Mean w(x) (sel / unc) | Excess Brier | CLT UCB | Maurer-Pontil EB UCB | FARD Max Δp |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in all_results:
        cf_fard = r["counterfactual_invariance_5seed"].get("hirisk_fard_max_diff", 0.0)
        for fd in r.get("fard_diagnostics_5seed", []):
            lines.append(
                f"| {r['domain']} (`{r['dataset']}`) | {fd['seed']} | "
                f"{fd['sigma_llm_sq']:.3f} | {fd['mean_v_stu']:.4f} | "
                f"{fd['selected_gamma']:.1f} / {fd['unconstrained_best_gamma']:.1f} | "
                f"{fd['mean_w_active']:.3f} / {fd['mean_w_unconstrained']:.3f} | "
                f"{fd['excess_brier_mean']:+.5f} | {fd['clt_ucb']:+.5f} | "
                f"{fd['bernstein_ucb']:+.4f} | {cf_fard:.8f} |"
            )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run zero-leakage 5-seed journal experiments.")
    parser.add_argument("--max-workers", type=int, default=3, help="Concurrent API workers.")
    args = parser.parse_args()

    all_results = []
    for cfg in DOMAIN_CONFIGS:
        res = run_domain_journal(cfg, max_workers=args.max_workers)
        all_results.append(res)

    out_json = Path(OUTPUT_DIR) / "journal_results.json"
    out_md = Path(OUTPUT_DIR) / "journal_results_summary.md"
    out_json.write_text(json.dumps({"domains": all_results}, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_summary_markdown(all_results, out_md)
    print(f"\nSaved zero-leakage journal JSON: {out_json}")
    print(f"Saved zero-leakage journal summary: {out_md}")


if __name__ == "__main__":
    main()
