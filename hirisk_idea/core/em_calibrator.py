"""EM-based Verbal-to-Numeric Calibrator for Vanilla IDEA and HiRisk-IDEA."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit as sigmoid
from scipy.special import logit
from sklearn.isotonic import IsotonicRegression

from hirisk_idea.config import VERBAL_PRIOR_CENTERS


@dataclass
class FeatureSpec:
    """Feature expansion specification ensuring consistent train/cal/test transforms."""

    mode: str
    binary_cols: list[str]
    continuous_cols: list[str]
    medians: dict[str, float] = field(default_factory=dict)
    knots: dict[str, list[float]] = field(default_factory=dict)
    basis_means: dict[str, float] = field(default_factory=dict)
    basis_stds: dict[str, float] = field(default_factory=dict)
    base_names: list[str] = field(default_factory=list)
    base_source_col: list[str] = field(default_factory=list)
    base_is_continuous: list[bool] = field(default_factory=list)
    base_is_hinge: list[bool] = field(default_factory=list)
    interaction_pairs: list[tuple[int, int]] = field(default_factory=list)
    interaction_names: list[str] = field(default_factory=list)


def fit_feature_spec(
    X_df: pd.DataFrame,
    binary_cols: list[str],
    continuous_cols: list[str],
    mode: str = "mixed",
    quantiles: tuple[float, ...] | None = None,
    max_interactions: int = 0,
    exclude_interaction_cols: list[str] | None = None,
    y_screen: np.ndarray | None = None,
) -> FeatureSpec:
    """Fit binary, linear, additive_hinge, gam_sparse, or mixed feature specification."""
    if mode not in ("binary", "linear", "additive_hinge", "mixed", "gam_sparse"):
        raise ValueError(
            f"mode must be 'binary', 'linear', 'additive_hinge', 'mixed', or 'gam_sparse', got {mode!r}"
        )

    if quantiles is None:
        if mode == "additive_hinge":
            eff_quantiles: tuple[float, ...] = (0.50,)
        elif mode == "mixed":
            eff_quantiles = (0.25, 0.50, 0.75)
        elif mode == "gam_sparse":
            eff_quantiles = (0.25, 0.50, 0.75) if len(X_df) < 300 else (0.10, 0.25, 0.50, 0.75, 0.90)
        else:
            eff_quantiles = ()
    else:
        eff_quantiles = quantiles if mode in ("additive_hinge", "mixed", "gam_sparse") else ()

    spec = FeatureSpec(mode=mode, binary_cols=list(binary_cols), continuous_cols=list(continuous_cols))
    rep_indices: list[int] = []

    for col in binary_cols:
        spec.base_names.append(col)
        spec.base_source_col.append(col)
        spec.base_is_continuous.append(False)
        spec.base_is_hinge.append(False)
        rep_indices.append(len(spec.base_names) - 1)

    for col in continuous_cols:
        vals = X_df[col].to_numpy(dtype=float)
        if mode == "binary":
            med = float(np.median(vals))
            spec.medians[col] = med
            b_name = f"{col}__high"
            spec.base_names.append(b_name)
            spec.base_source_col.append(col)
            spec.base_is_continuous.append(False)
            spec.base_is_hinge.append(False)
            rep_indices.append(len(spec.base_names) - 1)
        else:
            lin_mean = float(np.mean(vals))
            lin_std = float(np.std(vals))
            lin_std = lin_std if lin_std > 1e-8 else 1.0
            lin_name = f"{col}__lin"
            spec.basis_means[lin_name] = lin_mean
            spec.basis_stds[lin_name] = lin_std
            spec.base_names.append(lin_name)
            spec.base_source_col.append(col)
            spec.base_is_continuous.append(True)
            spec.base_is_hinge.append(False)
            rep_indices.append(len(spec.base_names) - 1)

            knot_vals = sorted(set(float(np.quantile(vals, q)) for q in eff_quantiles))
            kept_knots: list[float] = []
            for k_idx, t in enumerate(knot_vals):
                hinge = np.maximum(0.0, vals - t)
                h_mean = float(np.mean(hinge))
                h_std = float(np.std(hinge))
                if h_std <= 1e-8:
                    continue
                k_name = f"{col}__knot_{k_idx}"
                kept_knots.append(t)
                spec.basis_means[k_name] = h_mean
                spec.basis_stds[k_name] = h_std
                spec.base_names.append(k_name)
                spec.base_source_col.append(col)
                spec.base_is_continuous.append(True)
                spec.base_is_hinge.append(True)
            spec.knots[col] = kept_knots

    if mode in ("binary", "mixed"):
        for idx_a in range(len(rep_indices)):
            for idx_b in range(idx_a + 1, len(rep_indices)):
                i = rep_indices[idx_a]
                j = rep_indices[idx_b]
                spec.interaction_pairs.append((i, j))
                spec.interaction_names.append(f"{spec.base_names[i]}*{spec.base_names[j]}")
    elif mode == "gam_sparse" and max_interactions > 0 and y_screen is not None:
        excl = set(exclude_interaction_cols or [])
        valid_reps = [r for r in rep_indices if spec.base_source_col[r] not in excl]
        y_arr_sc = np.asarray(y_screen, dtype=float)
        obs_sc = np.isfinite(y_arr_sc)
        if np.sum(obs_sc) >= 8 and len(valid_reps) >= 2:
            X_b_tmp, _ = transform_with_spec(X_df, spec)
            y_c = y_arr_sc[obs_sc] - float(np.mean(y_arr_sc[obs_sc]))
            y_norm = float(np.linalg.norm(y_c))
            scored_pairs: list[tuple[float, int, int]] = []
            if y_norm > 1e-12:
                for idx_a in range(len(valid_reps)):
                    for idx_b in range(idx_a + 1, len(valid_reps)):
                        i = valid_reps[idx_a]
                        j = valid_reps[idx_b]
                        prod = X_b_tmp[obs_sc, i] * X_b_tmp[obs_sc, j]
                        p_c = prod - float(np.mean(prod))
                        denom = float(np.linalg.norm(p_c)) * y_norm
                        corr = abs(float(p_c @ y_c)) / denom if denom > 1e-12 else 0.0
                        scored_pairs.append((corr, i, j))
                scored_pairs.sort(key=lambda item: item[0], reverse=True)
                for _, i, j in scored_pairs[: int(max_interactions)]:
                    spec.interaction_pairs.append((i, j))
                    spec.interaction_names.append(f"{spec.base_names[i]}*{spec.base_names[j]}")

    return spec


def transform_with_spec(X_df: pd.DataFrame, spec: FeatureSpec) -> tuple[np.ndarray, np.ndarray]:
    """Transform X_df into (X_base, X_inter) using a fitted FeatureSpec."""
    n = len(X_df)
    base_cols_arrays: list[np.ndarray] = []

    for col in spec.binary_cols:
        base_cols_arrays.append(X_df[col].to_numpy(dtype=float))

    for col in spec.continuous_cols:
        vals = X_df[col].to_numpy(dtype=float)
        if spec.mode == "binary":
            arr = (vals > spec.medians[col]).astype(float)
            base_cols_arrays.append(arr)
        else:
            lin_name = f"{col}__lin"
            lin_arr = (vals - spec.basis_means[lin_name]) / spec.basis_stds[lin_name]
            base_cols_arrays.append(lin_arr)
            for k_idx, t in enumerate(spec.knots.get(col, [])):
                k_name = f"{col}__knot_{k_idx}"
                if k_name in spec.basis_means:
                    hinge = np.maximum(0.0, vals - t)
                    h_arr = (hinge - spec.basis_means[k_name]) / spec.basis_stds[k_name]
                    base_cols_arrays.append(h_arr)

    X_base = np.column_stack(base_cols_arrays) if base_cols_arrays else np.zeros((n, 0), dtype=float)
    if spec.interaction_pairs:
        inter_arrays = [X_base[:, i] * X_base[:, j] for i, j in spec.interaction_pairs]
        X_inter = np.column_stack(inter_arrays)
    else:
        X_inter = np.zeros((n, 0), dtype=float)
    return X_base, X_inter


class IDEACalibrator:
    """Interpretable parametric decision model trained via Verbal-to-Numeric EM."""

    def __init__(
        self,
        mode: str = "mixed",
        l1_inter: float = 0.05,
        l2_inter: float = 0.50,
        l2_main: float = 0.05,
        l2_hinge: float | None = None,
        em_iters: int = 10,
        model_blend_tau: float = 0.35,
        prior_anchor_weight: float = 1.0,
        verbal_priors: list[float] | None = None,
        monotonic_signs: dict[str, int] | None = None,
        enforce_verbal_spacing: bool = True,
        quantiles: tuple[float, ...] | None = None,
        max_interactions: int = 0,
        exclude_interaction_cols: list[str] | None = None,
        label_smoothing: float = 0.05,
    ) -> None:
        self.mode = mode
        self.l1_inter = float(l1_inter)
        self.l2_inter = float(l2_inter)
        self.l2_main = float(l2_main)
        self.l2_hinge = float(l2_hinge) if l2_hinge is not None else float(l2_main)
        self.em_iters = int(em_iters)
        self.model_blend_tau = float(model_blend_tau)
        self.prior_anchor_weight = float(prior_anchor_weight)
        self.verbal_priors = np.asarray(verbal_priors or VERBAL_PRIOR_CENTERS, dtype=float)
        self.monotonic_signs = dict(monotonic_signs) if monotonic_signs else {}
        self.enforce_verbal_spacing = bool(enforce_verbal_spacing)
        self.quantiles = quantiles
        self.max_interactions = int(max_interactions)
        self.exclude_interaction_cols = list(exclude_interaction_cols) if exclude_interaction_cols else []
        self.label_smoothing = float(np.clip(label_smoothing, 0.0, 0.49))

        self.spec_: FeatureSpec | None = None
        self.alpha_: float = 0.0
        self.beta_: np.ndarray = np.zeros(0, dtype=float)
        self.gamma_: np.ndarray = np.zeros(0, dtype=float)
        self.cal_a_: float = 1.0
        self.cal_b_: float = 0.0
        self.decision_threshold_: float = 0.5
        self.verbal_centers_: np.ndarray = self.verbal_priors.copy()
        self.X_fit_df_: pd.DataFrame | None = None
        self.p_post_fit_: np.ndarray | None = None

    def get_beta_l2_and_bounds(
        self, base_mask: np.ndarray | None = None
    ) -> tuple[np.ndarray, list[tuple[float | None, float | None]]]:
        """Return split L2 penalties (main vs hinge) and monotonicity box bounds for beta."""
        if self.spec_ is None:
            raise RuntimeError("Calibrator must have spec_ before calling get_beta_l2_and_bounds().")
        n_base = len(self.spec_.base_names)
        mask = np.ones(n_base, dtype=bool) if base_mask is None else np.asarray(base_mask, dtype=bool)
        is_hinge_all = (
            self.spec_.base_is_hinge
            if len(self.spec_.base_is_hinge) == n_base
            else [False] * n_base
        )
        l2_list: list[float] = []
        bounds: list[tuple[float | None, float | None]] = []
        for idx, include in enumerate(mask):
            if not include:
                continue
            l2_list.append(self.l2_hinge if is_hinge_all[idx] else self.l2_main)
            src = self.spec_.base_source_col[idx]
            sign = int(self.monotonic_signs.get(src, 0))
            if sign > 0:
                bounds.append((0.0, None))
            elif sign < 0:
                bounds.append((None, 0.0))
            else:
                bounds.append((None, None))
        return np.asarray(l2_list, dtype=float), bounds

    def _fit_theta_lbfgs(
        self,
        X_base: np.ndarray,
        X_inter: np.ndarray,
        y_soft: np.ndarray,
        init_alpha: float = 0.0,
        init_beta: np.ndarray | None = None,
        init_gamma: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        n, d_b = X_base.shape
        d_g = X_inter.shape[1]

        l2_vec, beta_bounds = self.get_beta_l2_and_bounds()
        b0 = np.array(init_beta if init_beta is not None else np.zeros(d_b, dtype=float), dtype=float, copy=True)
        for idx, (lo, hi) in enumerate(beta_bounds):
            if lo is not None and b0[idx] < lo:
                b0[idx] = lo
            if hi is not None and b0[idx] > hi:
                b0[idx] = hi

        g0 = init_gamma if init_gamma is not None else np.zeros(d_g, dtype=float)
        g_pos0 = np.maximum(0.0, g0)
        g_neg0 = np.maximum(0.0, -g0)
        x0 = np.concatenate([[init_alpha], b0, g_pos0, g_neg0])

        bounds = [(None, None)] + beta_bounds + [(0.0, None)] * (2 * d_g)

        def _obj(params: np.ndarray) -> tuple[float, np.ndarray]:
            alpha = params[0]
            beta = params[1 : 1 + d_b]
            g_pos = params[1 + d_b : 1 + d_b + d_g]
            g_neg = params[1 + d_b + d_g :]
            gamma = g_pos - g_neg

            logits = alpha + X_base @ beta + (X_inter @ gamma if d_g > 0 else 0.0)
            probs = sigmoid(logits)
            eps = 1e-9
            bce = -np.mean(y_soft * np.log(probs + eps) + (1.0 - y_soft) * np.log(1.0 - probs + eps))
            reg_main = 0.5 * float(np.sum(l2_vec * (beta**2)))
            reg_inter = (
                self.l1_inter * float(np.sum(g_pos + g_neg))
                + 0.5 * self.l2_inter * float(np.sum(gamma**2))
            )
            loss = float(bce + reg_main + reg_inter)

            diff = (probs - y_soft) / n
            grad_alpha = float(np.sum(diff))
            grad_beta = X_base.T @ diff + l2_vec * beta
            if d_g > 0:
                grad_gamma_bce = X_inter.T @ diff + self.l2_inter * gamma
                grad_g_pos = grad_gamma_bce + self.l1_inter
                grad_g_neg = -grad_gamma_bce + self.l1_inter
            else:
                grad_g_pos = np.zeros(0, dtype=float)
                grad_g_neg = np.zeros(0, dtype=float)
            grad = np.concatenate([[grad_alpha], grad_beta, grad_g_pos, grad_g_neg])
            return loss, grad

        res = minimize(_obj, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 300})
        p_opt = res.x
        alpha_opt = float(p_opt[0])
        beta_opt = p_opt[1 : 1 + d_b].copy()
        gamma_opt = (p_opt[1 + d_b : 1 + d_b + d_g] - p_opt[1 + d_b + d_g :]).copy()
        # Snap exact Elastic Net near-zeros to 0.0 for clean interpretability
        gamma_opt[np.abs(gamma_opt) < 1e-6] = 0.0
        return alpha_opt, beta_opt, gamma_opt

    def _update_verbal_centers(
        self,
        verbal_indices: np.ndarray,
        p_post: np.ndarray,
        y_true: np.ndarray | None = None,
        y_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        m_levels = len(self.verbal_priors)
        raw_means = np.zeros(m_levels, dtype=float)
        weights = np.zeros(m_levels, dtype=float)
        if y_true is None:
            target_vals = np.asarray(p_post, dtype=float)
        elif y_mask is None:
            target_vals = 0.5 * np.asarray(y_true, dtype=float) + 0.5 * np.asarray(p_post, dtype=float)
        else:
            y_arr = np.asarray(y_true, dtype=float)
            obs = np.asarray(y_mask, dtype=bool)
            target_vals = np.array(p_post, dtype=float, copy=True)
            target_vals[obs] = 0.5 * y_arr[obs] + 0.5 * target_vals[obs]

        for m in range(m_levels):
            mask = verbal_indices == m
            cnt = float(np.sum(mask))
            sum_p = float(np.sum(target_vals[mask])) if cnt > 0 else 0.0
            raw_means[m] = (sum_p + self.prior_anchor_weight * self.verbal_priors[m]) / (
                cnt + self.prior_anchor_weight
            )
            weights[m] = cnt + self.prior_anchor_weight

        iso = IsotonicRegression(y_min=0.02, y_max=0.98, increasing=True)
        mono = iso.fit_transform(np.arange(m_levels, dtype=float), raw_means, sample_weight=weights)
        if self.enforce_verbal_spacing:
            for m in range(1, m_levels):
                if mono[m] <= mono[m - 1] + 0.015:
                    mono[m] = min(0.98, mono[m - 1] + 0.015)
        return np.clip(mono, 0.02, 0.98)

    def fit(
        self,
        X_df: pd.DataFrame,
        verbal_indices: np.ndarray | None,
        binary_cols: list[str],
        continuous_cols: list[str],
        y_true: np.ndarray | None = None,
        label_weight: float | np.ndarray = 0.5,
        y_mask: np.ndarray | None = None,
        p_unlabeled: np.ndarray | None = None,
        unlabeled_student_probs: np.ndarray | None = None,
        unlabeled_llm_weights: np.ndarray | None = None,
        use_dynamic_em_unlabeled: bool = False,
    ) -> "IDEACalibrator":
        """Fit decision model parameters and verbal-to-numeric mapping via grounded EM or pure-label fallback."""
        n_rows = len(X_df)
        v_idx = np.zeros(n_rows, dtype=int) if verbal_indices is None else np.asarray(verbal_indices, dtype=int)

        if np.ndim(label_weight) == 0:
            lw = np.full(n_rows, float(np.clip(label_weight, 0.0, 1.0)), dtype=float)
        else:
            lw = np.clip(np.asarray(label_weight, dtype=float), 0.0, 1.0)
            if len(lw) != n_rows:
                raise ValueError("Array label_weight must match X_df row count.")

        y_smooth = None
        y_arr = None
        obs_mask = None
        if y_true is not None:
            y_arr = np.asarray(y_true, dtype=int)
            y_smooth = np.where(y_arr == 1, 1.0 - self.label_smoothing, self.label_smoothing)
            obs_mask = np.ones(n_rows, dtype=bool) if y_mask is None else np.asarray(y_mask, dtype=bool)

        if (
            self.mode == "gam_sparse"
            and self.max_interactions > 0
            and y_smooth is not None
            and obs_mask is not None
            and bool(np.any(obs_mask))
        ):
            spec0 = fit_feature_spec(
                X_df,
                binary_cols=binary_cols,
                continuous_cols=continuous_cols,
                mode="gam_sparse",
                quantiles=self.quantiles,
                max_interactions=0,
            )
            self.spec_ = spec0
            X_b0, X_i0 = transform_with_spec(X_df, spec0)
            a0, b0, _ = self._fit_theta_lbfgs(X_b0[obs_mask], X_i0[obs_mask], y_smooth[obs_mask])
            p0 = sigmoid(a0 + X_b0 @ b0)
            y_screen = np.where(obs_mask, y_smooth - p0, np.nan)
            excl_inter = sorted(
                set(self.exclude_interaction_cols)
                | {c for c, s in self.monotonic_signs.items() if int(s) != 0}
            )
            self.spec_ = fit_feature_spec(
                X_df,
                binary_cols=binary_cols,
                continuous_cols=continuous_cols,
                mode="gam_sparse",
                quantiles=self.quantiles,
                max_interactions=self.max_interactions,
                exclude_interaction_cols=excl_inter,
                y_screen=y_screen,
            )
        else:
            self.spec_ = fit_feature_spec(
                X_df,
                binary_cols=binary_cols,
                continuous_cols=continuous_cols,
                mode=self.mode,
                quantiles=self.quantiles,
            )

        X_base, X_inter = transform_with_spec(X_df, self.spec_)

        self.verbal_centers_ = self.verbal_priors.copy()

        # Pure-label endpoint (w = 0): single supervised fit, bypass EM loop cleanly.
        if y_smooth is not None and obs_mask is not None and bool(np.all(obs_mask)) and bool(np.all(lw >= 1.0 - 1e-9)):
            alpha, beta, gamma = self._fit_theta_lbfgs(X_base, X_inter, y_smooth)
            self.alpha_ = alpha
            self.beta_ = beta
            self.gamma_ = gamma
            self.X_fit_df_ = X_df.copy()
            self.p_post_fit_ = y_smooth.copy()
            return self

        # Self-training endpoint (no LLM): supervised targets on observed rows, model pseudo-probs on unlabeled rows.
        if y_smooth is not None and obs_mask is not None and p_unlabeled is not None:
            y_self = np.where(obs_mask, y_smooth, np.clip(np.asarray(p_unlabeled, dtype=float), 0.01, 0.99))
            alpha, beta, gamma = self._fit_theta_lbfgs(X_base, X_inter, y_self)
            self.alpha_ = alpha
            self.beta_ = beta
            self.gamma_ = gamma
            self.X_fit_df_ = X_df.copy()
            self.p_post_fit_ = y_self.copy()
            return self

        use_unlab_blend = (
            unlabeled_llm_weights is not None
            and (unlabeled_student_probs is not None or use_dynamic_em_unlabeled)
            and obs_mask is not None
            and bool(np.any(~obs_mask))
        )
        if use_unlab_blend:
            p_stu_u = (
                np.clip(np.asarray(unlabeled_student_probs, dtype=float), 0.01, 0.99)
                if unlabeled_student_probs is not None
                else None
            )
            w_llm_u = np.clip(np.asarray(unlabeled_llm_weights, dtype=float), 0.0, 1.0)
        else:
            p_stu_u = None
            w_llm_u = None

        def _blend_post(p_em_vec: np.ndarray, p_dyn_model: np.ndarray | None = None) -> np.ndarray:
            if y_smooth is None or obs_mask is None:
                return np.clip(p_em_vec, 0.01, 0.99)
            out = p_em_vec.copy()
            out[obs_mask] = (1.0 - lw[obs_mask]) * p_em_vec[obs_mask] + lw[obs_mask] * y_smooth[obs_mask]
            if w_llm_u is not None and bool(np.any(~obs_mask)):
                unlab = ~obs_mask
                if use_dynamic_em_unlabeled:
                    if p_dyn_model is not None:
                        p_dyn = np.clip(np.asarray(p_dyn_model, dtype=float), 0.01, 0.99)
                        out[unlab] = w_llm_u[unlab] * p_em_vec[unlab] + (1.0 - w_llm_u[unlab]) * p_dyn[unlab]
                    else:
                        out[unlab] = p_em_vec[unlab]
                elif p_stu_u is not None:
                    out[unlab] = w_llm_u[unlab] * p_em_vec[unlab] + (1.0 - w_llm_u[unlab]) * p_stu_u[unlab]
            return np.clip(out, 0.01, 0.99)

        if y_smooth is not None and obs_mask is not None:
            prior_vec = self.verbal_centers_[v_idx]
            init_unlab = prior_vec if use_dynamic_em_unlabeled or p_stu_u is None else p_stu_u
            seed_p = np.where(obs_mask, y_smooth, init_unlab)
            self.verbal_centers_ = self._update_verbal_centers(v_idx, seed_p, y_true=y_arr, y_mask=obs_mask)
            p_post = _blend_post(self.verbal_centers_[v_idx])
        else:
            p_post = np.clip(self.verbal_centers_[v_idx], 0.01, 0.99)

        alpha, beta, gamma = self._fit_theta_lbfgs(X_base, X_inter, p_post)

        for _ in range(self.em_iters):
            logits_model = alpha + X_base @ beta + (X_inter @ gamma if X_inter.shape[1] > 0 else 0.0)
            p_model = np.clip(sigmoid(logits_model), 1e-4, 1.0 - 1e-4)
            p_verbal = np.clip(self.verbal_centers_[v_idx], 1e-4, 1.0 - 1e-4)
            eta_em = (1.0 - self.model_blend_tau) * logit(p_verbal) + self.model_blend_tau * logit(p_model)
            p_em = np.clip(sigmoid(eta_em), 0.01, 0.99)
            p_post = _blend_post(p_em, p_dyn_model=p_model)

            self.verbal_centers_ = self._update_verbal_centers(
                v_idx, p_em, y_true=y_arr, y_mask=obs_mask
            )
            alpha, beta, gamma = self._fit_theta_lbfgs(
                X_base, X_inter, p_post, init_alpha=alpha, init_beta=beta, init_gamma=gamma
            )

        self.alpha_ = alpha
        self.beta_ = beta
        self.gamma_ = gamma
        self.X_fit_df_ = X_df.copy()
        self.p_post_fit_ = p_post.copy()
        return self

    def transform(self, X_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Transform input DataFrame into model's (X_base, X_inter) matrices."""
        if self.spec_ is None:
            raise RuntimeError("IDEACalibrator must be fitted before transform().")
        return transform_with_spec(X_df, self.spec_)

    def predict_logits(self, X_df: pd.DataFrame) -> np.ndarray:
        """Compute raw decision logits."""
        X_base, X_inter = self.transform(X_df)
        logits = self.alpha_ + X_base @ self.beta_
        if X_inter.shape[1] > 0 and len(self.gamma_) > 0:
            logits = logits + X_inter @ self.gamma_
        return logits

    def predict_proba(self, X_df: pd.DataFrame) -> np.ndarray:
        """Compute calibrated probability P(O = 1 | f) = sigmoid(cal_a * logit + cal_b)."""
        return np.asarray(sigmoid(self.cal_a_ * self.predict_logits(X_df) + self.cal_b_), dtype=float)

    def get_factor_weights(self, top_k: int = 12) -> dict[str, list[tuple[str, float]]]:
        """Return sorted main effect weights and active pairwise interactions."""
        if self.spec_ is None:
            return {"main_effects": [], "interactions": []}
        main = sorted(
            zip(self.spec_.base_names, [float(w) for w in self.beta_]),
            key=lambda item: abs(item[1]),
            reverse=True,
        )[:top_k]
        inter = sorted(
            [(name, float(w)) for name, w in zip(self.spec_.interaction_names, self.gamma_) if abs(w) > 1e-6],
            key=lambda item: abs(item[1]),
            reverse=True,
        )[:top_k]
        return {"main_effects": main, "interactions": inter}


def fit_global_monotonic_calibration(
    oof_logits: np.ndarray,
    y_true: np.ndarray,
    prior_reg: float = 1e-3,
) -> tuple[float, float]:
    """Fit shared global monotonic calibration p = sigmoid(a * z + b), a > 0 on OOF logits."""
    z = np.asarray(oof_logits, dtype=float)
    y = np.asarray(y_true, dtype=float)
    n = float(len(y))
    if n == 0:
        return 1.0, 0.0

    def _obj(params: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = float(params[0]), float(params[1])
        logits = a * z + b
        p = sigmoid(logits)
        eps = 1e-9
        bce = -np.mean(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps))
        reg = prior_reg * ((a - 1.0) ** 2 + b**2)
        diff = (p - y) / n
        grad_a = float(np.sum(diff * z)) + 2.0 * prior_reg * (a - 1.0)
        grad_b = float(np.sum(diff)) + 2.0 * prior_reg * b
        return float(bce + reg), np.array([grad_a, grad_b], dtype=float)

    res = minimize(
        _obj,
        np.array([1.0, 0.0], dtype=float),
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.05, 10.0), (-5.0, 5.0)],
    )
    return float(res.x[0]), float(res.x[1])
