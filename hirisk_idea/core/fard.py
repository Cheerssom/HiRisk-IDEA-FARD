"""Fisher-Adaptive Risk-Controlled Distillation (FARD) for sample-wise LLM supervision."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit as sigmoid
from scipy.special import logit
from scipy.stats import norm
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .conformal_gate import compute_aurc_from_conf
from .em_calibrator import IDEACalibrator
from .intervention import _sensitive_masks


def _build_non_sens_design(
    calibrator: IDEACalibrator,
    X_df: pd.DataFrame,
    sensitive_cols: list[str],
) -> np.ndarray:
    """Build design matrix [1, R_base, R_inter] excluding sensitive terms for CF invariance."""
    sens_base, sens_inter = _sensitive_masks(calibrator, sensitive_cols)
    non_sens_base = ~sens_base
    non_sens_inter = ~sens_inter
    X_b, X_i = calibrator.transform(X_df)
    r_b = X_b[:, non_sens_base]
    r_i = X_i[:, non_sens_inter] if np.any(non_sens_inter) else np.zeros((len(X_df), 0), dtype=float)
    ones = np.ones((len(X_df), 1), dtype=float)
    return np.hstack([ones, r_b, r_i])


def compute_laplace_fisher_variance(
    calibrator: IDEACalibrator,
    X_obs_df: pd.DataFrame,
    X_query_df: pd.DataFrame,
    sensitive_cols: list[str],
) -> np.ndarray:
    """Compute closed-form Laplace-Fisher epistemic variance v_stu(x) = phi(x)^T H_obs^{-1} phi(x)."""
    if calibrator.spec_ is None:
        raise RuntimeError("Calibrator must be fitted before computing Laplace-Fisher variance.")
    n_obs = float(max(1, len(X_obs_df)))
    phi_obs = _build_non_sens_design(calibrator, X_obs_df, sensitive_cols)
    phi_query = _build_non_sens_design(calibrator, X_query_df, sensitive_cols)

    p_obs = np.clip(sigmoid(calibrator.predict_logits(X_obs_df)), 1e-4, 1.0 - 1e-4)
    fisher_weights = p_obs * (1.0 - p_obs)

    sens_base, sens_inter = _sensitive_masks(calibrator, sensitive_cols)
    l2_base, _ = calibrator.get_beta_l2_and_bounds(base_mask=~sens_base)
    n_non_sens_inter = int(np.sum(~sens_inter))
    l2_inter = np.full(n_non_sens_inter, max(float(calibrator.l2_inter), 1e-6), dtype=float)
    prior_prec = np.concatenate([[1e-4], n_obs * l2_base, n_obs * l2_inter])

    hessian = phi_obs.T @ (fisher_weights[:, None] * phi_obs) + np.diag(prior_prec)
    solved = np.linalg.solve(hessian, phi_query.T)
    v_stu = np.sum(phi_query.T * solved, axis=0)
    return np.maximum(v_stu, 1e-8)


def estimate_teacher_oof_variance(
    v_obs: np.ndarray,
    y_obs: np.ndarray,
    seed: int = 42,
    prior_n0: float = 0.0,
    prior_sigma_sq: float = 1.5,
) -> float:
    """Estimate dimensionless teacher noise-to-signal variance sigma_llm^2 strictly inside observed rows."""
    v_arr = np.asarray(v_obs, dtype=int)
    y_arr = np.asarray(y_obs, dtype=int)
    n_obs = len(y_arr)
    min_cls = min(int(np.sum(y_arr == 0)), int(np.sum(y_arr == 1)))
    if n_obs < 6 or min_cls < 2:
        return float(np.clip(prior_sigma_sq, 0.1, 10.0)) if prior_n0 > 0.0 else 1.0

    n_splits = min(3, min_cls)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_p = np.zeros(n_obs, dtype=float)
    for in_tr, in_va in skf.split(v_arr.reshape(-1, 1), y_arr):
        iso = IsotonicRegression(y_min=0.02, y_max=0.98, out_of_bounds="clip").fit(v_arr[in_tr], y_arr[in_tr])
        oof_p[in_va] = iso.predict(v_arr[in_va])

    b_llm = float(np.mean((y_arr.astype(float) - oof_p) ** 2))
    p_bar = float(np.mean(y_arr))
    var_y = max(0.05, p_bar * (1.0 - p_bar))
    denom = max(0.04, var_y - 0.5 * b_llm)
    raw_ratio = float(np.clip(b_llm / denom, 0.1, 10.0))
    if prior_n0 > 0.0:
        shrunk = (float(n_obs) * raw_ratio + float(prior_n0) * float(prior_sigma_sq)) / (
            float(n_obs) + float(prior_n0)
        )
        return float(np.clip(shrunk, 0.1, 10.0))
    return raw_ratio


def sample_wise_fisher_weights(
    v_stu: np.ndarray,
    sigma_llm_sq: float,
    gamma: float,
) -> np.ndarray:
    """Compute Fisher-inspired adaptive distillation weights w_gamma(x) = gamma * v_stu(x) / (gamma * v_stu(x) + sigma_llm^2)."""
    v_arr = np.maximum(np.asarray(v_stu, dtype=float), 0.0)
    if gamma <= 0.0:
        return np.zeros_like(v_arr, dtype=float)
    gv = float(gamma) * v_arr
    return np.clip(gv / (gv + max(float(sigma_llm_sq), 1e-6)), 0.0, 0.99)


def empirical_bernstein_ucb(
    diffs: np.ndarray,
    delta: float = 0.10,
    value_range: float = 2.0,
) -> float:
    """Maurer & Pontil (2009) Empirical-Bernstein upper confidence bound on E[diffs]."""
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    if n <= 1:
        return float("inf")
    mean_d = float(np.mean(d))
    var_d = float(np.var(d, ddof=1))
    log_term = float(np.log(2.0 / max(delta, 1e-9)))
    return float(mean_d + np.sqrt(2.0 * var_d * log_term / n) + (7.0 * value_range * log_term) / (3.0 * (n - 1)))


def paired_clt_ucb(diffs: np.ndarray, delta: float = 0.10) -> float:
    """Asymptotic one-sided paired normal upper confidence bound on E[diffs]."""
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    if n <= 1:
        return float("inf")
    se_d = float(np.std(d, ddof=1) / np.sqrt(n))
    z_q = float(norm.ppf(1.0 - max(min(delta, 0.49), 1e-6)))
    return float(np.mean(d) + z_q * se_d)


def select_risk_controlled_gamma(
    oof_brier_by_gamma: dict[float, np.ndarray],
    delta: float = 0.10,
    tau_risk: float = 0.0,
    use_eb: bool = False,
) -> tuple[float, dict[str, float]]:
    """Select optimal gamma > 0 certified safe relative to gamma=0.0, else fall back to 0.0."""
    if 0.0 not in oof_brier_by_gamma:
        raise ValueError("oof_brier_by_gamma must include baseline gamma=0.0.")

    base_vec = np.asarray(oof_brier_by_gamma[0.0], dtype=float)
    pos_gammas = sorted(g for g in oof_brier_by_gamma.keys() if g > 0.0)
    m_hyp = max(1, len(pos_gammas))
    delta_adj = float(delta) / float(m_hyp)

    best_unconstrained_g = 0.0
    best_mean_diff = 0.0
    best_cert_g = 0.0
    best_cert_diff = 0.0

    cand_stats: dict[float, dict[str, float]] = {}
    for g in pos_gammas:
        cand_vec = np.asarray(oof_brier_by_gamma[g], dtype=float)
        diffs = cand_vec - base_vec
        mean_d = float(np.mean(diffs))
        clt_ucb = paired_clt_ucb(diffs, delta=delta_adj)
        eb_ucb = empirical_bernstein_ucb(diffs, delta=delta_adj, value_range=2.0)
        cand_stats[g] = {"mean_d": mean_d, "clt_ucb": clt_ucb, "eb_ucb": eb_ucb}

        if mean_d < best_mean_diff:
            best_mean_diff = mean_d
            best_unconstrained_g = float(g)

        gate_val = eb_ucb if use_eb else clt_ucb
        if mean_d < 0.0 and gate_val <= float(tau_risk) and mean_d < best_cert_diff:
            best_cert_diff = mean_d
            best_cert_g = float(g)

    rep_g = best_cert_g if best_cert_g > 0.0 else best_unconstrained_g
    rep_stat = cand_stats.get(rep_g, {"mean_d": 0.0, "clt_ucb": 0.0, "eb_ucb": 0.0})
    diag = {
        "selected_gamma": float(best_cert_g),
        "reported_candidate_gamma": float(rep_g),
        "unconstrained_best_gamma": float(best_unconstrained_g),
        "gate_type": "eb" if use_eb else "clt",
        "selected_is_certified": float(best_cert_g > 0.0),
        "excess_brier_mean": float(rep_stat["mean_d"]),
        "clt_ucb": float(rep_stat["clt_ucb"]),
        "bernstein_ucb": float(rep_stat["eb_ucb"]),
        "clt_certified": float(rep_stat["mean_d"] < 0.0 and rep_stat["clt_ucb"] <= float(tau_risk)),
        "eb_certified": float(rep_stat["mean_d"] < 0.0 and rep_stat["eb_ucb"] <= float(tau_risk)),
    }
    return float(best_cert_g), diag


def compute_epistemic_confidence(
    probs: np.ndarray,
    v_stu: np.ndarray,
    v_ref_median: float,
    lam: float,
) -> np.ndarray:
    """Epistemic-aware confidence combining predictive margin and normalized Fisher leverage."""
    p = np.asarray(probs, dtype=float)
    margin = np.maximum(p, 1.0 - p)
    if lam <= 0.0:
        return margin
    v_arr = np.maximum(np.asarray(v_stu, dtype=float), 0.0)
    denom = 1.0 + float(lam) * (v_arr / max(float(v_ref_median), 1e-8))
    return margin / denom


def select_epistemic_lambda_oof(
    y_true: np.ndarray,
    oof_probs: np.ndarray,
    oof_v_stu: np.ndarray,
    threshold: float,
    lam_grid: tuple[float, ...] = (0.0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50),
) -> tuple[float, float]:
    """Select epistemic uncertainty penalty lambda minimizing OOF AURC strictly inside X_tr."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(oof_probs, dtype=float)
    v_arr = np.maximum(np.asarray(oof_v_stu, dtype=float), 0.0)
    y_pred = (p_arr >= float(threshold)).astype(int)
    v_ref = max(float(np.median(v_arr)) if len(v_arr) > 0 else 1.0, 1e-8)

    best_lam = 0.0
    best_aurc = float("inf")
    for lam in lam_grid:
        conf = compute_epistemic_confidence(p_arr, v_arr, v_ref, float(lam))
        aurc = compute_aurc_from_conf(y_arr, y_pred, conf)
        if aurc < best_aurc - 1e-12:
            best_aurc = aurc
            best_lam = float(lam)
    return float(best_lam), float(v_ref)


def compute_threshold_aligned_confidence(probs: np.ndarray, threshold: float) -> np.ndarray:
    """Plug-in threshold-aligned correctness confidence P(y_hat = Y | p, t*) (Bayes-optimal under conditional calibration) for y_hat = 1{p >= t*}."""
    p_raw = np.asarray(probs, dtype=float)
    p_clip = np.clip(p_raw, 1e-6, 1.0 - 1e-6)
    return np.where(p_raw >= float(threshold), p_clip, 1.0 - p_clip)


def fit_error_prob_confidence_oof(
    oof_probs: np.ndarray,
    oof_v_stu: np.ndarray,
    y_true: np.ndarray,
    threshold: float,
    seed: int = 42,
) -> dict:
    """Fit OOF-gated correctness-probability ranker P(correct | logit(conf_exact), log(1+v/v_ref))."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(oof_probs, dtype=float)
    v_arr = np.maximum(np.asarray(oof_v_stu, dtype=float), 0.0)
    v_ref = max(float(np.median(v_arr)) if len(v_arr) > 0 else 1.0, 1e-8)

    m = compute_threshold_aligned_confidence(p_arr, threshold)
    m_logit = logit(np.clip(m, 1e-6, 1.0 - 1e-6))
    u = np.log1p(v_arr / v_ref)
    y_pred = (p_arr >= float(threshold)).astype(int)
    is_correct = (y_pred == y_arr).astype(int)

    aurc_m_raw = float(compute_aurc_from_conf(y_arr, y_pred, m))
    min_cls = min(int(np.sum(is_correct == 0)), int(np.sum(is_correct == 1))) if len(y_arr) > 0 else 0
    if len(y_arr) < 12 or min_cls < 3:
        return {
            "use_fisher": False,
            "full_coef_valid": False,
            "threshold": float(threshold),
            "v_ref": float(v_ref),
            "coef": [1.0, 0.0],
            "intercept": 0.0,
            "oof_aurc_m_raw": aurc_m_raw,
            "oof_aurc_m": aurc_m_raw,
            "oof_aurc_mu": aurc_m_raw,
        }

    n_splits = min(3, min_cls)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    X_m = m_logit.reshape(-1, 1)
    X_mu = np.column_stack([m_logit, u])
    oof_cm = np.zeros(len(y_arr), dtype=float)
    oof_cmu = np.zeros(len(y_arr), dtype=float)

    for in_tr, in_va in skf.split(X_mu, is_correct):
        clf_m = LogisticRegression(C=1.0, max_iter=500, random_state=seed).fit(X_m[in_tr], is_correct[in_tr])
        oof_cm[in_va] = clf_m.predict_proba(X_m[in_va])[:, 1]
        clf_mu = LogisticRegression(C=1.0, max_iter=500, random_state=seed).fit(X_mu[in_tr], is_correct[in_tr])
        fold_valid = bool(clf_mu.coef_[0][0] > 0.0 and clf_mu.coef_[0][1] <= 0.0)
        oof_cmu[in_va] = clf_mu.predict_proba(X_mu[in_va])[:, 1] if fold_valid else m[in_va]

    oof_aurc_m = float(compute_aurc_from_conf(y_arr, y_pred, oof_cm))
    oof_aurc_mu = float(compute_aurc_from_conf(y_arr, y_pred, oof_cmu))
    clf_full = LogisticRegression(C=1.0, max_iter=500, random_state=seed).fit(X_mu, is_correct)
    full_coef_valid = bool(clf_full.coef_[0][0] > 0.0 and clf_full.coef_[0][1] <= 0.0)
    use_fisher = bool(full_coef_valid and oof_aurc_mu < min(aurc_m_raw, oof_aurc_m) - 5e-4)
    return {
        "use_fisher": use_fisher,
        "full_coef_valid": full_coef_valid,
        "threshold": float(threshold),
        "v_ref": float(v_ref),
        "coef": [float(c) for c in clf_full.coef_[0]],
        "intercept": float(clf_full.intercept_[0]),
        "oof_aurc_m_raw": aurc_m_raw,
        "oof_aurc_m": oof_aurc_m,
        "oof_aurc_mu": oof_aurc_mu,
    }


def predict_error_prob_confidence(
    probs: np.ndarray,
    v_stu: np.ndarray,
    model_dict: dict,
) -> np.ndarray:
    """Predict correctness confidence (falls back to Bayes-optimal threshold confidence when gate is False)."""
    t_star = float(model_dict["threshold"])
    m = compute_threshold_aligned_confidence(probs, t_star)
    if not bool(model_dict.get("use_fisher", False)):
        return m
    m_logit = logit(np.clip(m, 1e-6, 1.0 - 1e-6))
    v_ref = max(float(model_dict["v_ref"]), 1e-8)
    u = np.log1p(np.maximum(np.asarray(v_stu, dtype=float), 0.0) / v_ref)
    c0, c1 = model_dict["coef"]
    b = float(model_dict["intercept"])
    return np.asarray(sigmoid(b + float(c0) * m_logit + float(c1) * u), dtype=float)
