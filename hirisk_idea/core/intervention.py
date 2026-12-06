"""Mathematical parameter interventions: Direct Zeroing, Orthogonal Proxy Debiasing, and Slope Control."""

from __future__ import annotations

import copy
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit as sigmoid
from sklearn.metrics import f1_score

from .em_calibrator import IDEACalibrator


def _sensitive_masks(calibrator: IDEACalibrator, sensitive_cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    if calibrator.spec_ is None:
        raise RuntimeError("Calibrator must be fitted before applying interventions.")
    sens_set = set(sensitive_cols)
    sens_base = np.array([src in sens_set for src in calibrator.spec_.base_source_col], dtype=bool)
    sens_inter = np.array(
        [bool(sens_base[i] or sens_base[j]) for i, j in calibrator.spec_.interaction_pairs],
        dtype=bool,
    )
    return sens_base, sens_inter


def direct_zero_intervention(calibrator: IDEACalibrator, sensitive_cols: list[str]) -> IDEACalibrator:
    """Vanilla IDEA intervention: strictly zero sensitive main effects and interactions."""
    mod = copy.deepcopy(calibrator)
    sens_base, sens_inter = _sensitive_masks(mod, sensitive_cols)
    mod.beta_[sens_base] = 0.0
    if len(mod.gamma_) > 0:
        mod.gamma_[sens_inter] = 0.0
    return mod


def orthogonal_proxy_debias_intervention(
    calibrator: IDEACalibrator,
    X_fit_df: pd.DataFrame,
    sensitive_cols: list[str],
    X_cov_df: pd.DataFrame | None = None,
    svd_tol: float = 1e-10,
) -> IDEACalibrator:
    """HiRisk-IDEA v1: zero sensitive terms AND parameterize theta_R in exact SVD nullspace ker(Cov(S, R))."""
    mod = direct_zero_intervention(calibrator, sensitive_cols)
    if mod.p_post_fit_ is None:
        raise RuntimeError("Calibrator lacks fitted soft targets p_post_fit_ for orthogonal refitting.")

    sens_base, sens_inter = _sensitive_masks(mod, sensitive_cols)
    non_sens_base = ~sens_base
    # Keep inactive zeroed interactions fixed at 0.0 to avoid high-dimensional overfitting.
    active_non_sens_inter = (~sens_inter) & (np.abs(mod.gamma_) > 1e-6)

    cov_df = X_cov_df if X_cov_df is not None else X_fit_df
    X_base_cov, X_inter_cov = mod.transform(cov_df)
    S_cov = X_base_cov[:, sens_base]
    R_base_cov = X_base_cov[:, non_sens_base]
    R_inter_cov = (
        X_inter_cov[:, active_non_sens_inter]
        if np.any(active_non_sens_inter)
        else np.zeros((len(cov_df), 0), dtype=float)
    )
    R_cov = np.hstack([R_base_cov, R_inter_cov])

    X_base_fit, X_inter_fit = mod.transform(X_fit_df)
    R_base_fit = X_base_fit[:, non_sens_base]
    R_inter_fit = (
        X_inter_fit[:, active_non_sens_inter]
        if np.any(active_non_sens_inter)
        else np.zeros((len(X_fit_df), 0), dtype=float)
    )
    R_fit = np.hstack([R_base_fit, R_inter_fit])

    d_rb = R_base_fit.shape[1]
    d_ri = R_inter_fit.shape[1]
    d_r = R_fit.shape[1]
    if S_cov.shape[1] == 0 or d_r == 0:
        mod.ortho_residual_norm_ = 0.0
        return mod

    S_c = S_cov - np.mean(S_cov, axis=0, keepdims=True)
    R_c = R_cov - np.mean(R_cov, axis=0, keepdims=True)
    cov_sr = (S_c.T @ R_c) / float(len(cov_df))  # shape (d_s, d_r)

    # Exact SVD nullspace basis V_null so C @ (V_null @ u) == 0 strictly
    _, s_vals, vt = np.linalg.svd(cov_sr, full_matrices=True)
    rank = int(np.sum(s_vals > svd_tol))
    v_null = vt[rank:].T  # shape (d_r, d_null)
    if v_null.shape[1] == 0:
        mod.beta_[non_sens_base] = 0.0
        if d_ri > 0:
            mod.gamma_[active_non_sens_inter] = 0.0
        mod.ortho_residual_norm_ = 0.0
        return mod

    y_soft = mod.p_post_fit_
    n_fit = float(len(X_fit_df))
    theta_init = np.concatenate([mod.beta_[non_sens_base], mod.gamma_[active_non_sens_inter]])
    u_init = v_null.T @ theta_init
    x0 = np.concatenate([[mod.alpha_], u_init])

    def _obj(params: np.ndarray) -> tuple[float, np.ndarray]:
        alpha = params[0]
        u = params[1:]
        theta_r = v_null @ u
        b_r = theta_r[:d_rb]
        g_r = theta_r[d_rb:]

        logits = alpha + R_fit @ theta_r
        probs = sigmoid(logits)
        eps = 1e-9
        bce = -np.mean(y_soft * np.log(probs + eps) + (1.0 - y_soft) * np.log(1.0 - probs + eps))
        reg_inter = 0.5 * mod.l2_inter * float(np.sum(g_r**2))
        reg_main = 0.5 * mod.l2_main * float(np.sum(b_r**2))
        loss = float(bce + reg_main + reg_inter)

        diff = (probs - y_soft) / n_fit
        grad_alpha = float(np.sum(diff))
        grad_b_r = mod.l2_main * b_r
        grad_g_r = mod.l2_inter * g_r
        grad_theta = R_fit.T @ diff + np.concatenate([grad_b_r, grad_g_r])
        grad_u = v_null.T @ grad_theta
        return loss, np.concatenate([[grad_alpha], grad_u])

    res = minimize(_obj, x0, method="L-BFGS-B", jac=True, options={"maxiter": 300})
    mod.alpha_ = float(res.x[0])
    theta_opt = v_null @ res.x[1:]
    mod.ortho_residual_norm_ = float(np.linalg.norm(cov_sr @ theta_opt))
    mod.beta_[non_sens_base] = theta_opt[:d_rb]
    if d_ri > 0:
        g_opt = theta_opt[d_rb:]
        mod.gamma_[active_non_sens_inter] = g_opt
    return mod


def threshold_slope_intervention(
    calibrator: IDEACalibrator,
    target_col: str,
    scale_factor: float,
) -> IDEACalibrator:
    """Mathematically scale slope/main-effect weights of a target clinical or financial factor."""
    mod = copy.deepcopy(calibrator)
    if mod.spec_ is None:
        raise RuntimeError("Calibrator must be fitted before applying slope intervention.")
    mask_base = np.array([src == target_col for src in mod.spec_.base_source_col], dtype=bool)
    mod.beta_[mask_base] *= float(scale_factor)
    if len(mod.gamma_) > 0:
        mask_inter = np.array(
            [bool(mask_base[i] or mask_base[j]) for i, j in mod.spec_.interaction_pairs],
            dtype=bool,
        )
        mod.gamma_[mask_inter] *= float(scale_factor)
    return mod


def measure_counterfactual_flip_diff(
    predict_fn,
    X_df: pd.DataFrame,
    sensitive_cols: list[str],
) -> tuple[float, float]:
    """Measure (max_abs_diff, mean_abs_diff) when flipping sensitive attributes."""
    flipped = X_df.copy()
    for col in sensitive_cols:
        if col in flipped.columns:
            flipped[col] = 1.0 - flipped[col].astype(float)
    p_orig = np.asarray(predict_fn(X_df), dtype=float)
    p_flip = np.asarray(predict_fn(flipped), dtype=float)
    diffs = np.abs(p_orig - p_flip)
    return float(np.max(diffs)), float(np.mean(diffs))


def soft_fairness_debias_intervention(
    calibrator: IDEACalibrator,
    X_fit_df: pd.DataFrame,
    sensitive_cols: list[str],
    X_cov_df: pd.DataFrame | None = None,
    lambda_corr: float = 1.5,
    lambda_dpd: float = 1.0,
    dpd_temp: float = 0.5,
) -> IDEACalibrator:
    """HiRisk-IDEA v2: strictly zero sensitive terms AND jointly penalize probability-space proxy correlation + soft DPD."""
    mod = direct_zero_intervention(calibrator, sensitive_cols)
    if mod.p_post_fit_ is None:
        raise RuntimeError("Calibrator lacks fitted soft targets p_post_fit_ for soft fairness debiasing.")

    sens_base, sens_inter = _sensitive_masks(mod, sensitive_cols)
    non_sens_base = ~sens_base
    active_non_sens_inter = (~sens_inter) & (np.abs(mod.gamma_) > 1e-6)

    cov_df = X_cov_df if X_cov_df is not None else X_fit_df
    X_base_cov, X_inter_cov = mod.transform(cov_df)
    S_cov = X_base_cov[:, sens_base]
    R_base_cov = X_base_cov[:, non_sens_base]
    R_inter_cov = (
        X_inter_cov[:, active_non_sens_inter]
        if np.any(active_non_sens_inter)
        else np.zeros((len(cov_df), 0), dtype=float)
    )
    R_cov = np.hstack([R_base_cov, R_inter_cov])

    X_base_fit, X_inter_fit = mod.transform(X_fit_df)
    R_base_fit = X_base_fit[:, non_sens_base]
    R_inter_fit = (
        X_inter_fit[:, active_non_sens_inter]
        if np.any(active_non_sens_inter)
        else np.zeros((len(X_fit_df), 0), dtype=float)
    )
    R_fit = np.hstack([R_base_fit, R_inter_fit])

    d_rb = R_base_fit.shape[1]
    d_ri = R_inter_fit.shape[1]
    if S_cov.shape[1] == 0 or R_fit.shape[1] == 0:
        return mod

    n_fit = float(len(X_fit_df))
    n_cov = float(len(cov_df))
    y_soft = mod.p_post_fit_

    S_mean = np.mean(S_cov, axis=0, keepdims=True)
    S_std = np.std(S_cov, axis=0, keepdims=True) + 1e-6
    S_norm = (S_cov - S_mean) / S_std  # zero-mean unit-std columns

    s0 = S_cov[:, 0]
    g1 = s0 >= 0.5
    g0 = ~g1
    has_both_groups = bool(np.any(g1) and np.any(g0))
    n1 = float(np.sum(g1)) if has_both_groups else 1.0
    n0 = float(np.sum(g0)) if has_both_groups else 1.0

    theta_init = np.concatenate([mod.beta_[non_sens_base], mod.gamma_[active_non_sens_inter]])
    x0 = np.concatenate([[mod.alpha_], theta_init])

    def _obj(params: np.ndarray) -> tuple[float, np.ndarray]:
        alpha = params[0]
        theta_r = params[1:]
        b_r = theta_r[:d_rb]
        g_r = theta_r[d_rb:]

        logits_fit = alpha + R_fit @ theta_r
        p_fit = sigmoid(logits_fit)
        eps = 1e-9
        bce = -np.mean(y_soft * np.log(p_fit + eps) + (1.0 - y_soft) * np.log(1.0 - p_fit + eps))
        reg_loss = 0.5 * mod.l2_main * float(np.sum(b_r**2)) + 0.5 * mod.l2_inter * float(np.sum(g_r**2))

        logits_cov = alpha + R_cov @ theta_r
        p_cov = sigmoid(logits_cov)

        # Probability-space proxy correlation penalty
        cov_vec = (S_norm.T @ p_cov) / n_cov
        loss_corr = lambda_corr * float(np.sum(cov_vec**2))
        d_loss_dp_cov = (2.0 * lambda_corr / n_cov) * (S_norm @ cov_vec)
        grad_z_cov = d_loss_dp_cov * p_cov * (1.0 - p_cov)

        # Soft Demographic Parity Difference penalty on primary sensitive attribute
        loss_dpd = 0.0
        if has_both_groups and lambda_dpd > 0.0:
            p_soft = sigmoid(logits_cov / dpd_temp)
            dpd_diff = float(np.mean(p_soft[g1]) - np.mean(p_soft[g0]))
            loss_dpd = lambda_dpd * (dpd_diff**2)
            dp_soft_dz = (p_soft * (1.0 - p_soft)) / dpd_temp
            grad_z_dpd = np.zeros(len(cov_df), dtype=float)
            grad_z_dpd[g1] = (2.0 * lambda_dpd * dpd_diff / n1) * dp_soft_dz[g1]
            grad_z_dpd[g0] = (-2.0 * lambda_dpd * dpd_diff / n0) * dp_soft_dz[g0]
            grad_z_cov = grad_z_cov + grad_z_dpd

        loss = float(bce + reg_loss + loss_corr + loss_dpd)
        grad_z_fit = (p_fit - y_soft) / n_fit

        grad_alpha = float(np.sum(grad_z_fit) + np.sum(grad_z_cov))
        grad_reg = np.concatenate([mod.l2_main * b_r, mod.l2_inter * g_r])
        grad_theta = R_fit.T @ grad_z_fit + R_cov.T @ grad_z_cov + grad_reg
        return loss, np.concatenate([[grad_alpha], grad_theta])

    res = minimize(_obj, x0, method="L-BFGS-B", jac=True, options={"maxiter": 350})
    mod.alpha_ = float(res.x[0])
    theta_opt = res.x[1:]
    mod.beta_[non_sens_base] = theta_opt[:d_rb]
    if d_ri > 0:
        g_opt = theta_opt[d_rb:]
        g_opt[np.abs(g_opt) < 1e-6] = 0.0
        mod.gamma_[active_non_sens_inter] = g_opt
    return mod


def aligned_fairness_debias_intervention(
    calibrator: IDEACalibrator,
    X_fit_df: pd.DataFrame,
    sensitive_cols: list[str],
    X_cov_df: pd.DataFrame | None = None,
    decision_logit_boundary: float = 0.0,
    cal_a: float = 1.0,
    cal_b: float = 0.0,
    eps_dpd: float = 0.10,
    eps_corr: float = 0.15,
    lambda_corr: float = 8.0,
    lambda_dpd: float = 8.0,
    dpd_temp: float = 0.35,
) -> IDEACalibrator:
    """HiRisk-IDEA v3: deployment-threshold-aligned soft DPD + scale-invariant Pearson proxy control."""
    mod = direct_zero_intervention(calibrator, sensitive_cols)
    if mod.p_post_fit_ is None:
        raise RuntimeError("Calibrator lacks fitted soft targets p_post_fit_ for aligned fairness debiasing.")

    sens_base, sens_inter = _sensitive_masks(mod, sensitive_cols)
    non_sens_base = ~sens_base
    active_non_sens_inter = (~sens_inter) & (np.abs(mod.gamma_) > 1e-6)

    cov_df = X_cov_df if X_cov_df is not None else X_fit_df
    X_base_cov, X_inter_cov = mod.transform(cov_df)
    S_cov = X_base_cov[:, sens_base]
    R_base_cov = X_base_cov[:, non_sens_base]
    R_inter_cov = (
        X_inter_cov[:, active_non_sens_inter]
        if np.any(active_non_sens_inter)
        else np.zeros((len(cov_df), 0), dtype=float)
    )
    R_cov = np.hstack([R_base_cov, R_inter_cov])

    X_base_fit, X_inter_fit = mod.transform(X_fit_df)
    R_base_fit = X_base_fit[:, non_sens_base]
    R_inter_fit = (
        X_inter_fit[:, active_non_sens_inter]
        if np.any(active_non_sens_inter)
        else np.zeros((len(X_fit_df), 0), dtype=float)
    )
    R_fit = np.hstack([R_base_fit, R_inter_fit])

    d_rb = R_base_fit.shape[1]
    d_ri = R_inter_fit.shape[1]
    if S_cov.shape[1] == 0 or R_fit.shape[1] == 0:
        return mod

    n_fit = float(len(X_fit_df))
    n_cov = float(len(cov_df))
    y_soft = mod.p_post_fit_

    S_c = S_cov - np.mean(S_cov, axis=0, keepdims=True)
    S_std = np.sqrt(np.mean(S_c**2, axis=0, keepdims=True) + 1e-6)
    S_norm = S_c / S_std

    s0 = S_cov[:, 0]
    g1 = s0 >= 0.5
    g0 = ~g1
    has_both_groups = bool(np.any(g1) and np.any(g0))
    n1 = float(np.sum(g1)) if has_both_groups else 1.0
    n0 = float(np.sum(g0)) if has_both_groups else 1.0

    l2_vec, beta_bounds = mod.get_beta_l2_and_bounds(base_mask=non_sens_base)
    b_init = np.array(mod.beta_[non_sens_base], dtype=float, copy=True)
    for idx, (lo, hi) in enumerate(beta_bounds):
        if lo is not None and b_init[idx] < lo:
            b_init[idx] = lo
        if hi is not None and b_init[idx] > hi:
            b_init[idx] = hi

    theta_init = np.concatenate([b_init, mod.gamma_[active_non_sens_inter]])
    x0 = np.concatenate([[mod.alpha_], theta_init])
    bounds = [(None, None)] + beta_bounds + [(None, None)] * d_ri

    def _obj(params: np.ndarray) -> tuple[float, np.ndarray]:
        alpha = params[0]
        theta_r = params[1:]
        b_r = theta_r[:d_rb]
        g_r = theta_r[d_rb:]

        logits_fit = alpha + R_fit @ theta_r
        p_fit = sigmoid(logits_fit)
        eps = 1e-9
        bce = -np.mean(y_soft * np.log(p_fit + eps) + (1.0 - y_soft) * np.log(1.0 - p_fit + eps))
        reg_loss = 0.5 * float(np.sum(l2_vec * (b_r**2))) + 0.5 * mod.l2_inter * float(np.sum(g_r**2))

        logits_cov = alpha + R_cov @ theta_r
        grad_z_cov = np.zeros(len(cov_df), dtype=float)

        # Scale-invariant Pearson correlation penalty on deployed probabilities sigmoid(cal_a * z + cal_b)
        p_dep = sigmoid(cal_a * logits_cov + cal_b)
        p_c = p_dep - np.mean(p_dep)
        sigma_p = float(np.sqrt(np.mean(p_c**2) + 1e-6))
        p_tilde = p_c / sigma_p
        r_vec = (S_norm.T @ p_tilde) / n_cov
        e_r = np.sign(r_vec) * np.maximum(0.0, np.abs(r_vec) - eps_corr)
        loss_corr_val = lambda_corr * float(np.sum(e_r**2))
        if np.any(e_r != 0.0) and lambda_corr > 0.0:
            g_ptilde = (2.0 * lambda_corr / n_cov) * (S_norm @ e_r)
            dot_mean = float(np.mean(g_ptilde * p_tilde))
            g_pdep = (g_ptilde - float(np.mean(g_ptilde)) - p_tilde * dot_mean) / sigma_p
            grad_z_cov = grad_z_cov + g_pdep * cal_a * p_dep * (1.0 - p_dep)

        # Deployment-boundary-aligned soft DPD penalty around decision_logit_boundary
        loss_dpd_val = 0.0
        if has_both_groups and lambda_dpd > 0.0:
            p_soft = sigmoid((logits_cov - decision_logit_boundary) / dpd_temp)
            d_val = float(np.mean(p_soft[g1]) - np.mean(p_soft[g0]))
            e_d = float(np.sign(d_val) * max(0.0, abs(d_val) - eps_dpd))
            loss_dpd_val = lambda_dpd * (e_d**2)
            if e_d != 0.0:
                dp_soft_dz = (p_soft * (1.0 - p_soft)) / dpd_temp
                grad_z_dpd = np.zeros(len(cov_df), dtype=float)
                grad_z_dpd[g1] = (2.0 * lambda_dpd * e_d / n1) * dp_soft_dz[g1]
                grad_z_dpd[g0] = (-2.0 * lambda_dpd * e_d / n0) * dp_soft_dz[g0]
                grad_z_cov = grad_z_cov + grad_z_dpd

        loss = float(bce + reg_loss + loss_corr_val + loss_dpd_val)
        grad_z_fit = (p_fit - y_soft) / n_fit

        grad_alpha = float(np.sum(grad_z_fit) + np.sum(grad_z_cov))
        grad_reg = np.concatenate([l2_vec * b_r, mod.l2_inter * g_r])
        grad_theta = R_fit.T @ grad_z_fit + R_cov.T @ grad_z_cov + grad_reg
        return loss, np.concatenate([[grad_alpha], grad_theta])

    res = minimize(_obj, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 350})
    mod.alpha_ = float(res.x[0])
    theta_opt = res.x[1:]
    mod.beta_[non_sens_base] = theta_opt[:d_rb]
    if d_ri > 0:
        g_opt = theta_opt[d_rb:]
        g_opt[np.abs(g_opt) < 1e-6] = 0.0
        mod.gamma_[active_non_sens_inter] = g_opt
    return mod


def select_shared_threshold(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
    sens_oof: np.ndarray | None = None,
    max_dpd: float | None = 0.22,
    use_exact_cutpoints: bool = False,
) -> tuple[float, bool]:
    """Select a single global decision threshold maximizing Macro-F1 (returns (t_star, constraint_satisfied))."""
    oof_probs = np.asarray(oof_probs, dtype=float)
    y_true = np.asarray(y_true, dtype=int)
    if use_exact_cutpoints:
        uniq = np.unique(np.sort(oof_probs))
        mids = 0.5 * (uniq[:-1] + uniq[1:]) if len(uniq) > 1 else np.array([0.5])
        grid = np.linspace(0.20, 0.80, 61)
        candidates = np.unique(np.concatenate([mids, grid]))
    else:
        candidates = np.linspace(0.25, 0.75, 51)

    if len(candidates) == 0:
        return 0.5, False

    n = len(oof_probs)
    order = np.argsort(oof_probs, kind="mergesort")
    p_sorted = oof_probs[order]
    y_sorted = y_true[order]

    cut_k = np.searchsorted(p_sorted, candidates, side="left")
    y_is_pos = (y_sorted == 1).astype(float)
    pref_pos = np.concatenate([[0.0], np.cumsum(y_is_pos)])
    p_tot = float(pref_pos[-1])

    tp = p_tot - pref_pos[cut_k]
    n_pred_pos = float(n) - cut_k.astype(float)
    fp = n_pred_pos - tp
    fn = pref_pos[cut_k]
    tn = cut_k.astype(float) - fn

    denom_pos = 2.0 * tp + fp + fn
    f1_pos = np.where(denom_pos > 0.0, (2.0 * tp) / np.where(denom_pos > 0.0, denom_pos, 1.0), 0.0)
    denom_neg = 2.0 * tn + fn + fp
    f1_neg = np.where(denom_neg > 0.0, (2.0 * tn) / np.where(denom_neg > 0.0, denom_neg, 1.0), 0.0)

    has_pos_true = p_tot > 0.0
    has_neg_true = (float(n) - p_tot) > 0.0
    if has_pos_true and has_neg_true:
        f1_arr = 0.5 * (f1_pos + f1_neg)
    elif has_pos_true:
        # Match sklearn f1_score(average="macro") when only label 1 is in y_true:
        # if preds also predict class 0 somewhere (cut_k > 0), macro averages over {0, 1}; else over {1}.
        f1_arr = np.where((cut_k > 0), 0.5 * (f1_pos + f1_neg), f1_pos)
    else:
        f1_arr = np.where((n_pred_pos > 0.0), 0.5 * (f1_pos + f1_neg), f1_neg)

    best_t_all = float(candidates[int(np.argmax(f1_arr))])

    has_sens = sens_oof is not None and max_dpd is not None and np.any(sens_oof == 0) and np.any(sens_oof == 1)
    if has_sens:
        g1_sorted = (sens_oof[order] == 1).astype(float)
        g0_sorted = (sens_oof[order] == 0).astype(float)
        pref_g1 = np.concatenate([[0.0], np.cumsum(g1_sorted)])
        pref_g0 = np.concatenate([[0.0], np.cumsum(g0_sorted)])
        n1 = float(pref_g1[-1])
        n0 = float(pref_g0[-1])
        dpd_arr = np.abs((n1 - pref_g1[cut_k]) / n1 - (n0 - pref_g0[cut_k]) / n0)
        valid = dpd_arr <= float(max_dpd)
        if bool(np.any(valid)):
            best_t_constrained = float(candidates[int(np.argmax(np.where(valid, f1_arr, -1.0)))])
            return best_t_constrained, True

    return best_t_all, False


