"""Structural Bias Decomposition Study: Theory, Synthetic Regimes, and Real-Data Waterfall."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit as sigmoid
from scipy.special import logit
from sklearn.model_selection import StratifiedKFold, train_test_split

from hirisk_idea.config import OUTPUT_DIR, VERBAL_PRIOR_CENTERS
from hirisk_idea.core import (
    IDEACalibrator,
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
)
from hirisk_idea.data import load_domain_dataset
from hirisk_idea.eval import compute_all_metrics
from hirisk_idea.llm import CachedLLMClient

SEEDS = [42, 43, 44, 45, 46]

SYNTHETIC_REGIMES = [
    {
        "name": "Regime 1: Prior Shift Only",
        "short": "R1: Prior Shift",
        "delta_0": 1.8,
        "kappa": 1.0,
        "delta_s": 0.0,
        "rho": 0.0,
        "cutpoints": [-1.5, -0.4, 0.4, 1.5],
    },
    {
        "name": "Regime 2: Ordinal Scale Distortion",
        "short": "R2: Scale Distort",
        "delta_0": 0.0,
        "kappa": 0.35,
        "delta_s": 0.0,
        "rho": 0.0,
        "cutpoints": [-1.8, -1.0, -0.2, 0.6],
    },
    {
        "name": "Regime 3: Direct Sensitive Distortion",
        "short": "R3: Direct Bias",
        "delta_0": 1.0,
        "kappa": 0.8,
        "delta_s": 2.2,
        "rho": 0.0,
        "cutpoints": [-1.5, -0.4, 0.4, 1.5],
    },
    {
        "name": "Regime 4: Direct + Proxy Leakage",
        "short": "R4: Direct + Proxy",
        "delta_0": 1.0,
        "kappa": 0.8,
        "delta_s": 1.5,
        "rho": 0.75,
        "cutpoints": [-1.5, -0.4, 0.4, 1.5],
    },
]

STAGE_NAMES = [
    "Stage 0: Raw LLM Verbal",
    "Stage 1: EM Calibrated (No Interv)",
    "Stage 2: EM + Direct-Zero",
    "Stage 3: EM + Aligned-Fair (v3)",
    "Stage 4: EM + SVD-Null (v1)",
]


def _agg(seed_dicts: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for k in seed_dicts[0].keys():
        arr = np.asarray([d[k] for d in seed_dicts], dtype=float)
        out[k] = {
            "mean": float(np.nanmean(arr)),
            "std": float(np.nanstd(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "values": [float(v) for v in arr],
        }
    return out


def _fit_oof_calibrated(
    fit_fn,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    sens_tr: np.ndarray,
    X_te: pd.DataFrame,
    y_te: np.ndarray,
    sens_te: np.ndarray,
    seed: int,
    max_dpd: float | None = 0.22,
) -> tuple[dict[str, float], np.ndarray, float, IDEACalibrator, tuple[float, float, float]]:
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof_z = np.zeros(len(X_tr), dtype=float)
    for in_tr, in_va in skf.split(X_tr, y_tr):
        mod_f = fit_fn(in_tr)
        oof_z[in_va] = mod_f.predict_logits(X_tr.iloc[in_va].reset_index(drop=True))
    ca, cb = fit_global_monotonic_calibration(oof_z, y_tr)
    oof_p = sigmoid(ca * oof_z + cb)
    t_star, _ = select_shared_threshold(oof_p, y_tr, sens_tr, max_dpd=max_dpd, use_exact_cutpoints=True)

    mod_full = fit_fn(np.arange(len(X_tr)))
    mod_full.cal_a_ = ca
    mod_full.cal_b_ = cb
    mod_full.decision_threshold_ = t_star
    p_te = sigmoid(ca * mod_full.predict_logits(X_te) + cb)
    m = compute_all_metrics(y_te, p_te, sens_te, threshold=t_star)
    return m, p_te, t_star, mod_full, (ca, cb, t_star)


def _eval_stages_1_to_4(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    v_tr: np.ndarray,
    sens_tr: np.ndarray,
    X_te: pd.DataFrame,
    y_te: np.ndarray,
    sens_te: np.ndarray,
    bin_cols: list[str],
    cont_cols: list[str],
    sens_cols: list[str],
    seed: int,
    label_weight: float,
    eps_dpd: float,
    eps_corr: float,
    lambda_fair: float,
) -> dict[str, dict[str, float]]:
    def _fit_s1(sub):
        cal = IDEACalibrator(mode="linear", l2_main=0.05, em_iters=10, enforce_verbal_spacing=False)
        cal.fit(
            X_tr.iloc[sub].reset_index(drop=True),
            v_tr[sub],
            bin_cols,
            cont_cols,
            y_true=y_tr[sub],
            label_weight=label_weight,
        )
        return cal

    # Stage 1: EM Calibrated (No fairness intervention, unconstrained F1 threshold)
    m1, _, _, mod1, _ = _fit_oof_calibrated(
        _fit_s1, X_tr, y_tr, sens_tr, X_te, y_te, sens_te, seed, max_dpd=None
    )
    m1["cf_max_diff"], _ = measure_counterfactual_flip_diff(mod1.predict_proba, X_te, sens_cols)

    # Stage 2: EM + Direct-Zero (counterfactual invariance only, identical unconstrained threshold)
    m2, _, _, mod2, _ = _fit_oof_calibrated(
        lambda sub: direct_zero_intervention(_fit_s1(sub), sens_cols),
        X_tr, y_tr, sens_tr, X_te, y_te, sens_te, seed, max_dpd=None,
    )
    m2["cf_max_diff"], _ = measure_counterfactual_flip_diff(mod2.predict_proba, X_te, sens_cols)

    # Stage 3: EM + Aligned-Fair (v3) — strictly nested inner c0 boundary inside sub + identical threshold rule
    def _fit_s3(sub):
        X_s = X_tr.iloc[sub].reset_index(drop=True)
        y_s = y_tr[sub]
        v_s = v_tr[sub]
        sens_s = sens_tr[sub]
        n_in = 3 if (np.sum(y_s == 0) >= 3 and np.sum(y_s == 1) >= 3) else 2
        skf_in = StratifiedKFold(n_splits=n_in, shuffle=True, random_state=seed + len(sub))
        oof_in = np.zeros(len(X_s), dtype=float)
        for j_tr, j_va in skf_in.split(X_s, y_s):
            sub_idx_abs = np.asarray(sub)[j_tr]
            mod_in = direct_zero_intervention(_fit_s1(sub_idx_abs), sens_cols)
            oof_in[j_va] = mod_in.predict_logits(X_s.iloc[j_va].reset_index(drop=True))
        ca_in, cb_in = fit_global_monotonic_calibration(oof_in, y_s)
        t_in, _ = select_shared_threshold(
            sigmoid(ca_in * oof_in + cb_in), y_s, sens_s, max_dpd=None, use_exact_cutpoints=True
        )
        c0_in = (float(logit(np.clip(t_in, 1e-6, 1.0 - 1e-6))) - cb_in) / max(ca_in, 1e-8)

        return aligned_fairness_debias_intervention(
            _fit_s1(sub),
            X_s,
            sens_cols,
            X_cov_df=X_s,
            decision_logit_boundary=c0_in,
            cal_a=ca_in,
            cal_b=cb_in,
            eps_dpd=eps_dpd,
            eps_corr=eps_corr,
            lambda_corr=lambda_fair,
            lambda_dpd=lambda_fair,
        )

    m3, _, _, mod3, _ = _fit_oof_calibrated(
        _fit_s3, X_tr, y_tr, sens_tr, X_te, y_te, sens_te, seed, max_dpd=None
    )
    m3["cf_max_diff"], _ = measure_counterfactual_flip_diff(mod3.predict_proba, X_te, sens_cols)

    # Stage 4: EM + SVD-Null (v1) — identical threshold rule max_dpd=None isolates pure parameter projection
    def _fit_s4(sub):
        X_s = X_tr.iloc[sub].reset_index(drop=True)
        return orthogonal_proxy_debias_intervention(_fit_s1(sub), X_s, sens_cols, X_cov_df=X_s)

    m4, _, _, mod4, _ = _fit_oof_calibrated(
        _fit_s4, X_tr, y_tr, sens_tr, X_te, y_te, sens_te, seed, max_dpd=None
    )
    m4["cf_max_diff"], _ = measure_counterfactual_flip_diff(mod4.predict_proba, X_te, sens_cols)

    return {
        STAGE_NAMES[1]: m1,
        STAGE_NAMES[2]: m2,
        STAGE_NAMES[3]: m3,
        STAGE_NAMES[4]: m4,
    }


def _generate_synthetic_regime(regime: dict, seed: int, n_samples: int = 1500) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    s = rng.binomial(1, 0.5, size=n_samples).astype(float)
    s_std = 2.0 * s - 1.0  # zero mean, unit variance
    z1 = rng.normal(0.0, 1.0, size=n_samples)
    r2 = rng.normal(0.0, 1.0, size=n_samples)
    rho = float(regime["rho"])
    r1 = rho * s_std + np.sqrt(max(0.0, 1.0 - rho**2)) * z1

    eta_star = 1.2 * r1 - 1.0 * r2
    y = rng.binomial(1, sigmoid(eta_star)).astype(int)

    eps = rng.normal(0.0, 0.35, size=n_samples)
    eta_llm = regime["kappa"] * eta_star + regime["delta_0"] + regime["delta_s"] * s + eps
    eta_llm_flip = regime["kappa"] * eta_star + regime["delta_0"] + regime["delta_s"] * (1.0 - s) + eps

    cuts = np.asarray(regime["cutpoints"], dtype=float)
    v = np.digitize(eta_llm, cuts).astype(int)
    v_flip = np.digitize(eta_llm_flip, cuts).astype(int)

    X_df = pd.DataFrame({"S": s, "R1": r1, "R2": r2})
    return X_df, y, v, v_flip


def run_synthetic_decomposition() -> list[dict]:
    """Run controlled 4-regime x 5-seed synthetic verification of the Bias Decomposition Proposition."""
    priors = np.asarray(VERBAL_PRIOR_CENTERS, dtype=float)
    bin_cols = ["S"]
    cont_cols = ["R1", "R2"]
    sens_cols = ["S"]
    outputs: list[dict] = []

    for regime in SYNTHETIC_REGIMES:
        per_stage: dict[str, list[dict[str, float]]] = {s: [] for s in STAGE_NAMES}
        for seed in SEEDS:
            X_df, y, v, v_flip = _generate_synthetic_regime(regime, seed=seed, n_samples=1500)
            idx_all = np.arange(len(X_df))
            tr_idx, te_idx = train_test_split(idx_all, test_size=0.40, stratify=y, random_state=seed)
            X_tr = X_df.iloc[tr_idx].reset_index(drop=True)
            y_tr, v_tr = y[tr_idx], v[tr_idx]
            sens_tr = X_tr["S"].to_numpy(dtype=int)

            X_te = X_df.iloc[te_idx].reset_index(drop=True)
            y_te, v_te, v_te_flip = y[te_idx], v[te_idx], v_flip[te_idx]
            sens_te = X_te["S"].to_numpy(dtype=int)

            # Stage 0: Raw LLM Verbal
            p_raw = priors[v_te]
            p_raw_flip = priors[v_te_flip]
            m0 = compute_all_metrics(y_te, p_raw, sens_te, threshold=0.5)
            m0["cf_max_diff"] = float(np.max(np.abs(p_raw - p_raw_flip)))
            per_stage[STAGE_NAMES[0]].append(m0)

            s_metrics = _eval_stages_1_to_4(
                X_tr, y_tr, v_tr, sens_tr, X_te, y_te, sens_te,
                bin_cols=bin_cols, cont_cols=cont_cols, sens_cols=sens_cols,
                seed=seed, label_weight=0.20, eps_dpd=0.05, eps_corr=0.08, lambda_fair=12.0,
            )
            for sname, sdict in s_metrics.items():
                per_stage[sname].append(sdict)

        agg_stages = {sname: _agg(slist) for sname, slist in per_stage.items()}
        outputs.append({"regime": regime["name"], "short": regime["short"], "stages": agg_stages})

    # Verify theoretical predictions quantitatively across the 4 regimes
    r1, r2, r3, r4 = outputs
    for rx in (r1, r2):
        ece_0 = rx["stages"][STAGE_NAMES[0]]["ece"]["mean"]
        ece_1 = rx["stages"][STAGE_NAMES[1]]["ece"]["mean"]
        assert ece_1 < 0.40 * ece_0, f"{rx['regime']} EM calibration failed to reduce ECE >60%: {ece_0:.3f} -> {ece_1:.3f}"

    assert r3["stages"][STAGE_NAMES[1]]["cf_max_diff"]["mean"] > 0.10, "R3 Stage 1 should retain CF distortion!"
    assert r3["stages"][STAGE_NAMES[1]]["dpd"]["mean"] > 0.15, "R3 Stage 1 should retain DPD distortion!"
    assert r3["stages"][STAGE_NAMES[2]]["cf_max_diff"]["mean"] == 0.0, "R3 Stage 2 must achieve exact 0 CF diff!"

    assert r4["stages"][STAGE_NAMES[2]]["cf_max_diff"]["mean"] == 0.0, "R4 Stage 2 must achieve exact 0 CF diff!"
    assert r4["stages"][STAGE_NAMES[2]]["proxy_leakage"]["mean"] > 0.25, "R4 Stage 2 must retain residual proxy leakage!"
    assert r4["stages"][STAGE_NAMES[3]]["proxy_leakage"]["mean"] < 0.25 * r4["stages"][STAGE_NAMES[2]]["proxy_leakage"]["mean"], (
        "R4 Stage 3 (Aligned-Fair) must substantially reduce probability-space proxy leakage!"
    )
    # Finite-sample train-vs-test covariance drift + sigmoid nonlinearity leave small (~0.05-0.08) residual on held-out test
    assert r4["stages"][STAGE_NAMES[4]]["proxy_leakage"]["mean"] < 0.15, (
        "R4 Stage 4 (SVD-Null) must compress proxy leakage well below Stage 2!"
    )
    print("[Part A] All synthetic Bias Decomposition theoretical assertions PASSED!")
    return outputs


def run_real_waterfall(journal_json_path: Path) -> list[dict]:
    """Run identical 4-stage Bias Decomposition waterfall on real cached datasets (zero new API calls)."""
    jr = {d["domain"]: d for d in json.loads(journal_json_path.read_text(encoding="utf-8"))["domains"]}
    domain_specs = [
        ("german_credit", 120, 150),
        ("heart_disease", 100, 80),
        ("compas", 150, 200),
    ]
    priors = np.asarray(VERBAL_PRIOR_CENTERS, dtype=float)
    client = CachedLLMClient()
    results: list[dict] = []

    for dom_key, n_tr_pool, n_te_pool in domain_specs:
        ds = load_domain_dataset(dom_key)
        idx_all = np.arange(len(ds.X_df))
        idx_train_pool, idx_rest = train_test_split(idx_all, test_size=0.40, stratify=ds.y, random_state=42)
        _, idx_test_pool = train_test_split(idx_rest, test_size=0.60, stratify=ds.y[idx_rest], random_state=42)

        rel_train = correlated_sample_indices(
            ds.X_df.iloc[idx_train_pool].reset_index(drop=True),
            n_samples=min(n_tr_pool, len(idx_train_pool)),
            seed=42,
            strata_cols=ds.sensitive_cols + ds.binary_cols[:2],
        )
        cached_tr_idx = idx_train_pool[rel_train]
        if n_te_pool < len(idx_test_pool):
            _, te_sub = train_test_split(
                np.arange(len(idx_test_pool)), test_size=n_te_pool, stratify=ds.y[idx_test_pool], random_state=42
            )
            cached_te_idx = idx_test_pool[np.sort(te_sub)]
        else:
            cached_te_idx = idx_test_pool

        unused_pool = np.setdiff1d(idx_train_pool, cached_tr_idx)
        rng_fs = np.random.default_rng(42)
        pos_pool = unused_pool[ds.y[unused_pool] == 1]
        neg_pool = unused_pool[ds.y[unused_pool] == 0]
        fs_pos = rng_fs.choice(pos_pool, size=min(2, len(pos_pool)), replace=False) if len(pos_pool) else np.array([], dtype=int)
        fs_neg = rng_fs.choice(neg_pool, size=min(2, len(neg_pool)), replace=False) if len(neg_pool) else np.array([], dtype=int)
        fs_indices = np.concatenate([fs_pos, fs_neg]).astype(int)
        few_shot = [(ds.texts[int(i)], int(ds.y[int(i)])) for i in fs_indices]
        base_rate = float(np.mean(ds.y[idx_train_pool]))

        v_tr_pool, _ = collect_llm_verbal_ratings(
            client, ds, cached_tr_idx, max_workers=1, few_shot_examples=few_shot, base_rate=base_rate
        )
        v_te_pool, _ = collect_llm_verbal_ratings(
            client, ds, cached_te_idx, max_workers=1, few_shot_examples=few_shot, base_rate=base_rate
        )

        primary_sens = ds.sensitive_cols[0]
        prompt_cf_max = float(jr[ds.domain]["prompt_debias_eval"]["cf_prob_max_diff"])
        per_stage: dict[str, list[dict[str, float]]] = {s: [] for s in STAGE_NAMES}

        for seed in SEEDS:
            tr_pos, _ = train_test_split(
                np.arange(len(cached_tr_idx)), test_size=0.15, stratify=ds.y[cached_tr_idx], random_state=seed
            )
            te_pos, _ = train_test_split(
                np.arange(len(cached_te_idx)), test_size=0.15, stratify=ds.y[cached_te_idx], random_state=seed
            )
            tr_idx = cached_tr_idx[np.sort(tr_pos)]
            te_idx = cached_te_idx[np.sort(te_pos)]
            X_tr = ds.X_df.iloc[tr_idx].reset_index(drop=True)
            y_tr, v_tr = ds.y[tr_idx], v_tr_pool[np.sort(tr_pos)]
            sens_tr = X_tr[primary_sens].to_numpy(dtype=int)

            X_te = ds.X_df.iloc[te_idx].reset_index(drop=True)
            y_te, v_te = ds.y[te_idx], v_te_pool[np.sort(te_pos)]
            sens_te = X_te[primary_sens].to_numpy(dtype=int)

            # Stage 0: Raw LLM Verbal (CF max diff reported from cached Prompt-Debias test pairs)
            p_raw = priors[v_te]
            m0 = compute_all_metrics(y_te, p_raw, sens_te, threshold=0.5)
            m0["cf_max_diff"] = prompt_cf_max
            per_stage[STAGE_NAMES[0]].append(m0)

            s_metrics = _eval_stages_1_to_4(
                X_tr, y_tr, v_tr, sens_tr, X_te, y_te, sens_te,
                bin_cols=ds.binary_cols, cont_cols=ds.continuous_cols, sens_cols=ds.sensitive_cols,
                seed=seed, label_weight=0.50, eps_dpd=0.10, eps_corr=0.15, lambda_fair=8.0,
            )
            for sname, sdict in s_metrics.items():
                per_stage[sname].append(sdict)

        results.append({"domain": ds.domain, "dataset": ds.name, "stages": {s: _agg(per_stage[s]) for s in STAGE_NAMES}})

    client.close()
    print("[Part B] Real-data 4-stage decomposition waterfall completed with zero new API calls!")
    return results


def run_fard_large_sample_verification() -> list[dict]:
    """Verify Proposition 1: O(1/n_obs) Fisher shrinkage and strict i.i.d. split Maurer-Pontil EB certification."""
    settings = [
        {"label": "Fisher Shrinkage: Helpful @ n_obs=120", "n_obs": 120, "n_cert": 600, "n_te": 600, "dim": 2, "corrupt": False, "check_eb": False},
        {"label": "Fisher Shrinkage: Helpful @ n_obs=900", "n_obs": 900, "n_cert": 600, "n_te": 600, "dim": 2, "corrupt": False, "check_eb": False},
        {"label": "Strict EB Split: Helpful Teacher (d=8, n_obs=60, n_cert=3000)", "n_obs": 60, "n_cert": 3000, "n_te": 1000, "dim": 8, "corrupt": False, "check_eb": True},
        {"label": "Strict EB Split: Misspecified Teacher (d=8, n_obs=60, n_cert=3000)", "n_obs": 60, "n_cert": 3000, "n_te": 1000, "dim": 8, "corrupt": True, "check_eb": True},
    ]
    bin_cols = ["S"]
    sens_cols = ["S"]
    gammas = (0.0, 0.5, 1.0, 2.0, 4.0)
    out_rows: list[dict] = []

    def _draw_block(rng_obj, n_rows: int, dim: int, w_vec: np.ndarray, corrupt_flag: bool):
        s_b = rng_obj.binomial(1, 0.5, size=n_rows).astype(float)
        R_b = rng_obj.normal(0.0, 1.0, size=(n_rows, dim))
        eta_star_b = R_b @ w_vec
        y_b = rng_obj.binomial(1, sigmoid(eta_star_b)).astype(int)
        if not corrupt_flag:
            noise_sd = 0.25 if dim == 2 else 0.30
            eta_llm_b = eta_star_b + rng_obj.normal(0.0, noise_sd, size=n_rows)
        else:
            w_mis = np.array([2.5, -2.2, -1.2, 1.2, -1.0, 1.0, -0.8, 0.8], dtype=float)
            eta_llm_b = R_b @ w_mis + rng_obj.normal(0.0, 0.30, size=n_rows)
        v_b = np.digitize(eta_llm_b, [-1.5, -0.4, 0.4, 1.5]).astype(int)
        data_dict = {"S": s_b}
        for k in range(dim):
            data_dict[f"R{k + 1}"] = R_b[:, k]
        return pd.DataFrame(data_dict), y_b, v_b

    for st in settings:
        per_seed = []
        d = int(st["dim"])
        cont_cols = [f"R{k}" for k in range(1, d + 1)]
        w_true = (
            np.array([1.2, -1.0], dtype=float)
            if d == 2
            else np.array([0.9, -0.8, 0.7, -0.7, 0.6, -0.6, 0.5, -0.5], dtype=float)
        )
        for seed in SEEDS:
            rng = np.random.default_rng(seed + 101 + 17 * d)
            # Three strictly independent i.i.d. draws (zero stratify=y coupling across train / cert / test)
            while True:
                X_tr, y_tr, v_tr = _draw_block(rng, int(st["n_obs"]), d, w_true, bool(st["corrupt"]))
                if min(int(np.sum(y_tr == 0)), int(np.sum(y_tr == 1))) >= 3:
                    break
            X_cert, y_cert, _ = _draw_block(rng, int(st["n_cert"]), d, w_true, bool(st["corrupt"]))
            X_te, y_te, _ = _draw_block(rng, int(st["n_te"]), d, w_true, bool(st["corrupt"]))

            min_cls = min(int(np.sum(y_tr == 0)), int(np.sum(y_tr == 1)))
            n_splits_tr = min(3, max(2, min_cls))
            skf = StratifiedKFold(n_splits=n_splits_tr, shuffle=True, random_state=seed)
            oof_z = {g: np.zeros(len(X_tr), dtype=float) for g in gammas}
            for in_tr, in_va in skf.split(X_tr, y_tr):
                X_s = X_tr.iloc[in_tr].reset_index(drop=True)
                X_v = X_tr.iloc[in_va].reset_index(drop=True)
                cal0 = IDEACalibrator(mode="linear", l2_main=0.05, em_iters=10, enforce_verbal_spacing=False)
                cal0.fit(X_s, None, bin_cols, cont_cols, y_true=y_tr[in_tr], label_weight=1.0)
                mod0 = direct_zero_intervention(cal0, sens_cols)
                sig_sq = estimate_teacher_oof_variance(v_tr[in_tr], y_tr[in_tr], seed=seed)
                v_stu = compute_laplace_fisher_variance(mod0, X_s, X_s, sens_cols)
                for g in gammas:
                    if g <= 0.0:
                        oof_z[g][in_va] = mod0.predict_logits(X_v)
                    else:
                        w_i = sample_wise_fisher_weights(v_stu, sig_sq, g)
                        cal_g = IDEACalibrator(mode="linear", l2_main=0.05, em_iters=10, enforce_verbal_spacing=False)
                        cal_g.fit(X_s, v_tr[in_tr], bin_cols, cont_cols, y_true=y_tr[in_tr], label_weight=(1.0 - w_i))
                        oof_z[g][in_va] = direct_zero_intervention(cal_g, sens_cols).predict_logits(X_v)

            # Full candidate models trained strictly inside X_tr; Platt calibration fitted strictly on X_tr OOF
            cal0_f = IDEACalibrator(mode="linear", l2_main=0.05, em_iters=10, enforce_verbal_spacing=False)
            cal0_f.fit(X_tr, None, bin_cols, cont_cols, y_true=y_tr, label_weight=1.0)
            mod0_f = direct_zero_intervention(cal0_f, sens_cols)
            sig_f = estimate_teacher_oof_variance(v_tr, y_tr, seed=seed)
            v_stu_f = compute_laplace_fisher_variance(mod0_f, X_tr, X_tr, sens_cols)

            cert_brier: dict[float, np.ndarray] = {}
            test_brier_by_g: dict[float, float] = {}
            for g in gammas:
                ca_g, cb_g = fit_global_monotonic_calibration(oof_z[g], y_tr)
                if g <= 0.0:
                    mod_full = mod0_f
                else:
                    w_full = sample_wise_fisher_weights(v_stu_f, sig_f, g)
                    cal_full = IDEACalibrator(mode="linear", l2_main=0.05, em_iters=10, enforce_verbal_spacing=False)
                    cal_full.fit(X_tr, v_tr, bin_cols, cont_cols, y_true=y_tr, label_weight=(1.0 - w_full))
                    mod_full = direct_zero_intervention(cal_full, sens_cols)

                # Evaluate frozen candidate strictly on independent i.i.d. X_cert and X_te
                p_cert_g = sigmoid(ca_g * mod_full.predict_logits(X_cert) + cb_g)
                cert_brier[g] = (y_cert.astype(float) - p_cert_g) ** 2
                p_te_g = sigmoid(ca_g * mod_full.predict_logits(X_te) + cb_g)
                test_brier_by_g[g] = float(np.mean((y_te.astype(float) - p_te_g) ** 2))

            g_sel, diag = select_risk_controlled_gamma(cert_brier, delta=0.10, tau_risk=0.0, use_eb=True)
            w_g2 = sample_wise_fisher_weights(v_stu_f, sig_f, 2.0)

            per_seed.append(
                {
                    "n_obs": float(len(X_tr)),
                    "n_cert": float(len(X_cert)),
                    "sigma_llm_sq": float(sig_f),
                    "mean_v_stu": float(np.mean(v_stu_f)),
                    "mean_w_at_g2": float(np.mean(w_g2)),
                    "eb_selected_gamma": float(g_sel),
                    "eb_certified": float(diag["eb_certified"]),
                    "eb_ucb": float(diag["bernstein_ucb"]),
                    "test_brier_pure": float(test_brier_by_g[0.0]),
                    "test_brier_fard": float(test_brier_by_g[g_sel]),
                }
            )
        out_rows.append({"setting": st["label"], "stats": _agg(per_seed)})

    # Verify Proposition 1 scaling & strict i.i.d. Maurer-Pontil Empirical-Bernstein certification
    v_small = out_rows[0]["stats"]["mean_v_stu"]["mean"]
    v_large = out_rows[1]["stats"]["mean_v_stu"]["mean"]
    assert v_large < 0.30 * v_small, f"Fisher variance must shrink O(1/n_obs): {v_small:.4f} -> {v_large:.4f}"

    helpful_eb = out_rows[2]["stats"]
    assert helpful_eb["eb_selected_gamma"]["mean"] > 0.0, (
        f"Helpful teacher on i.i.d. X_cert must pass strict EB certification! Got gamma={helpful_eb['eb_selected_gamma']['mean']:.2f}"
    )
    assert helpful_eb["eb_certified"]["mean"] >= 0.80, (
        f"Helpful teacher EB cert rate must be >= 0.80, got {helpful_eb['eb_certified']['mean']:.2f}"
    )
    assert helpful_eb["test_brier_fard"]["mean"] < helpful_eb["test_brier_pure"]["mean"], (
        f"EB-certified FARD must reduce test Brier: pure={helpful_eb['test_brier_pure']['mean']:.4f} vs fard={helpful_eb['test_brier_fard']['mean']:.4f}"
    )

    corrupt_eb = out_rows[3]["stats"]
    assert corrupt_eb["eb_selected_gamma"]["mean"] == 0.0, "Misspecified teacher MUST trigger safe EB fallback gamma=0!"
    assert corrupt_eb["eb_certified"]["mean"] == 0.0, "Misspecified teacher MUST have 0.0 EB certification rate!"
    print("[Part C] Proposition 1 (FARD Fisher scaling & strict split EB positive + fallback) assertions PASSED!")
    return out_rows


def _write_markdown(synthetic: list[dict], real_res: list[dict], fard_synth: list[dict], out_md: Path) -> None:
    lines = [
        "# Theoretical Propositions & Structural Bias Verification: FARD + Stage-Wise Elimination",
        "",
        "## 1. Proposition 1 (Fisher-Adaptive Precision Weighting & Finite-Sample Safe Distillation)",
        "",
        "Let $H_{\\text{obs}} = \\Phi_{\\text{obs}}^\\top \\operatorname{diag}(\\hat{p}_j(1-\\hat{p}_j))\\Phi_{\\text{obs}} + \\Lambda_{\\text{prior}}$ be the penalized Fisher/Laplace Hessian of the pure-label student excluding sensitive columns. Define each sample's counterfactual-invariant epistemic leverage $v_{\\text{stu}}(x_i) = \\phi(x_i)^\\top H_{\\text{obs}}^{-1}\\phi(x_i)$ and the teacher noise-to-signal ratio $\\hat{\\sigma}_{\\text{llm}}^2$. Setting sample-wise distillation weights",
        "$$w_\\gamma(x_i) = \\frac{\\gamma v_{\\text{stu}}(x_i)}{\\gamma v_{\\text{stu}}(x_i) + \\hat{\\sigma}_{\\text{llm}}^2} \\in [0, 1), \\qquad \\lambda_i = 1 - w_\\gamma(x_i)$$",
        "yields three structural properties: (i) *automatic asymptotic shrinkage* ($v_{\\text{stu}}(x_i) = O(1/n_{\\text{obs}}) \\to 0$ as $n_{\\text{obs}} \\to \\infty$); (ii) *teacher-quality adaptation* ($w_\\gamma \\to 0$ when $\\hat{\\sigma}_{\\text{llm}}^2 \\gg v_{\\text{stu}}$); and (iii) *two-tier risk certification*: (a) **exact finite-sample Maurer–Pontil Empirical-Bernstein (EB) certification** holds when candidate models fitted inside `X_tr` are evaluated on an **independent held-out certification split** `X_cert` (verified in Part C below for both positive certification on a helpful teacher and 100% rejection on a misspecified teacher with probability at least $1-\\delta$); and (b) in small-$n$ real-world benchmarks ($N_{\\text{tr}} \\le 150$) where holding out a large independent certification split is infeasible and distribution-free EB remainders ($\\approx 0.16$–$0.21$) are vacuous, empirical deployment uses the tighter paired CLT upper confidence bound ($\\tau_{\\text{risk}} = 0.003$) while reporting the exact Maurer–Pontil EB bound for transparency.",
        "",
        "## 2. Proposition 2 (Three-Component Bias Taxonomy & Stage-Wise Algebraic Properties)",
        "",
        "Consider an ordinal verbal assessment $V(x) \\in \\{0, \\dots, M-1\\}$ generated from latent score $\\tilde{\\eta}(x) = \\kappa \\eta^*(r) + \\Delta_0 + \\Delta_s s + \\varepsilon$ with $x=(s, r)$ and proxy covariance $\\Sigma_{SR} = \\operatorname{Cov}(s, r)$. Total error separates into three operationally distinct mechanisms (noting that $\\Delta_0$, $\\kappa$, and cutpoints $\\tau$ are observationally confounded under pure ordinal discretization without a location anchor, so calibration repairs them jointly):",
        "",
        "1. **Ordinal Calibration / Scale Shift** ($\\Delta_0, \\kappa, \\tau$): creates miscalibration ($\\mathrm{ECE} > 0$) repaired in **Stage 1** (EM + OOF Platt calibration), which does *not* eliminate direct sensitive distortion when $\\Delta_s \\neq 0$.",
        "2. **Direct Sensitive Distortion** ($\\Delta_s \\neq 0$): **Stage 2** ($\\theta_S \\leftarrow 0$) enforces an exact algebraic guarantee of bit-level counterfactual invariance ($\\mathrm{CF}(s) = 0$), yet leaves residual proxy correlation when $\\Sigma_{SR} \\neq 0$.",
        "3. **Residual Proxy Leakage** ($\\Sigma_{SR} \\neq 0$): **Stage 3** (nested `Aligned-Fair`) smoothly compresses probability-space Pearson correlation and deployment-threshold soft parity along a utility trade-off, whereas **Stage 4** (`SVD-Null`) enforces exact *training-sample* linear logit decorrelation ($\\hat{\\Sigma}_{SR}^{\\text{train}}\\theta_R = 0$, subject to finite-sample test covariance drift and sigmoid nonlinearity). Stages 1–4 below share an identical unconstrained `t*` threshold rule (`max_dpd=None`) to isolate pure parameter-level effects.",
        "",
        "## 3. Part A: Controlled Synthetic Bias Verification (4 Regimes × 5 Seeds)",
        "",
        "| Regime | Stage | AUROC ↑ | ECE ↓ | CF Max Δp ↓ | DPD ↓ | ProxyR ↓ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for reg in synthetic:
        for sname in STAGE_NAMES:
            st = reg["stages"][sname]
            lines.append(
                f"| {reg['short']} | {sname} | "
                f"{st['auroc']['mean']:.3f}±{st['auroc']['std']:.3f} | "
                f"{st['ece']['mean']:.3f}±{st['ece']['std']:.3f} | "
                f"{st['cf_max_diff']['mean']:.4f} | "
                f"{st['dpd']['mean']:.3f}±{st['dpd']['std']:.3f} | "
                f"{st['proxy_leakage']['mean']:.3f}±{st['proxy_leakage']['std']:.3f} |"
            )

    lines.extend(
        [
            "",
            "## 4. Part B: Real-Data 4-Stage Decomposition Waterfall (Identical Unconstrained Threshold Rule, 5-Seed)",
            "",
            "| Domain | Stage | AUROC ↑ | ECE ↓ | CF Max Δp ↓ | DPD ↓ | ProxyR ↓ |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in real_res:
        for sname in STAGE_NAMES:
            st = r["stages"][sname]
            cf_note = f"{st['cf_max_diff']['mean']:.4f}" + ("*" if sname == STAGE_NAMES[0] else "")
            lines.append(
                f"| {r['domain']} (`{r['dataset']}`) | {sname} | "
                f"{st['auroc']['mean']:.3f}±{st['auroc']['std']:.3f} | "
                f"{st['ece']['mean']:.3f}±{st['ece']['std']:.3f} | "
                f"{cf_note} | "
                f"{st['dpd']['mean']:.3f}±{st['dpd']['std']:.3f} | "
                f"{st['proxy_leakage']['mean']:.3f}±{st['proxy_leakage']['std']:.3f} |"
            )
    lines.extend(
        [
            "\n*Note: For Stage 0 (Raw LLM Verbal), CF Max Δp denotes the observed max flip across 25 cached Prompt-Debias counterfactual text pairs.",
            "",
            "## 5. Part C: FARD Fisher Scaling & Strict Split Empirical-Bernstein Certification (5-Seed)",
            "",
            "| Setting | n_obs / n_cert | σ²_llm | Mean v_stu | Mean w(x) (γ=2) | EB Selected γ | EB Cert Rate | Maurer-Pontil EB UCB | Test Brier (Pure → FARD) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for row in fard_synth:
        st = row["stats"]
        lines.append(
            f"| {row['setting']} | {int(round(st['n_obs']['mean']))} / {int(round(st['n_cert']['mean']))} | "
            f"{st['sigma_llm_sq']['mean']:.3f} | {st['mean_v_stu']['mean']:.4f} | "
            f"{st['mean_w_at_g2']['mean']:.3f} | {st['eb_selected_gamma']['mean']:.2f} | "
            f"{st['eb_certified']['mean']:.0%} | {st['eb_ucb']['mean']:+.4f} | "
            f"{st['test_brier_pure']['mean']:.4f} → {st['test_brier_fard']['mean']:.4f} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_fig6(synthetic: list[dict], real_res: list[dict], out_path: Path) -> None:
    plt.rcParams.update({"font.size": 9.0, "axes.titlesize": 10.0, "axes.labelsize": 9.0})
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.6))
    short_stages = ["S0:Raw", "S1:EM", "S2:Zero", "S3:Aligned", "S4:SVD"]
    x_s = np.arange(len(STAGE_NAMES))

    # Row 1: Synthetic Regimes isolating each theoretical bias source
    # Panel (0,0): ECE across Regimes 1 & 2 (Prior Shift & Scale Distortion) -> S1 EM fixes ECE
    ax = axes[0, 0]
    for reg, col, mk in [(synthetic[0], "#1b9e77", "o"), (synthetic[1], "#386cb0", "s")]:
        vals = [reg["stages"][s]["ece"]["mean"] for s in STAGE_NAMES]
        ax.plot(x_s, vals, marker=mk, linewidth=2.0, color=col, label=reg["short"])
    ax.set_xticks(x_s)
    ax.set_xticklabels(short_stages)
    ax.set_ylabel("ECE ↓")
    ax.set_title("(A) Synthetic Calibration Bias (R1–R2)")
    ax.legend(fontsize=8, frameon=True)
    ax.grid(alpha=0.3)

    # Panel (0,1): CF Max Diff on Regime 3 (Direct Sensitive Bias) -> S2 Direct-Zero drives CF -> 0
    ax = axes[0, 1]
    vals_cf = [synthetic[2]["stages"][s]["cf_max_diff"]["mean"] for s in STAGE_NAMES]
    vals_dpd = [synthetic[2]["stages"][s]["dpd"]["mean"] for s in STAGE_NAMES]
    ax.plot(x_s, vals_cf, "o-", linewidth=2.0, color="#e7298a", label="CF Max Δp (Direct)")
    ax.plot(x_s, vals_dpd, "s--", linewidth=2.0, color="#d95f02", label="DPD (Disparity)")
    ax.set_xticks(x_s)
    ax.set_xticklabels(short_stages)
    ax.set_ylabel("Sensitive Distortion ↓")
    ax.set_title("(B) Synthetic Direct Bias (R3: Δ_s = 2.2)")
    ax.legend(fontsize=8, frameon=True)
    ax.grid(alpha=0.3)

    # Panel (0,2): ProxyR & AUROC on Regime 4 (Proxy Leakage) -> S2 leaves ProxyR high, S3-S4 eliminate it
    ax = axes[0, 2]
    vals_pr = [synthetic[3]["stages"][s]["proxy_leakage"]["mean"] for s in STAGE_NAMES]
    vals_auc = [synthetic[3]["stages"][s]["auroc"]["mean"] for s in STAGE_NAMES]
    ax.plot(x_s, vals_pr, "o-", linewidth=2.0, color="#7570b3", label="ProxyR |r(p,S)| ↓")
    ax.plot(x_s, vals_auc, "^--", linewidth=2.0, color="#1b9e77", label="AUROC ↑")
    ax.set_xticks(x_s)
    ax.set_xticklabels(short_stages)
    ax.set_ylabel("Score / Proxy Corr")
    ax.set_title("(C) Synthetic Proxy Leakage (R4: ρ = 0.75)")
    ax.legend(fontsize=8, frameon=True)
    ax.grid(alpha=0.3)

    # Row 2: Real-Data Waterfall (ECE, CF Max Diff, ProxyR) across Finance, Healthcare, Law
    dom_styles = [("#1b9e77", "o"), ("#386cb0", "s"), ("#d95f02", "^")]
    for col_idx, (metric, ylabel, title) in enumerate(
        [
            ("ece", "Real ECE ↓", "(D) Real Datasets: Stage Waterfall (ECE ↓)"),
            ("cf_max_diff", "Real CF Max Δp ↓", "(E) Real Datasets: Counterfactual Flip ↓"),
            ("proxy_leakage", "Real ProxyR |r(p,S)| ↓", "(F) Real Datasets: Residual Proxy Leakage ↓"),
        ]
    ):
        ax_r = axes[1, col_idx]
        for r_dom, (col, mk) in zip(real_res, dom_styles):
            vals = [r_dom["stages"][s][metric]["mean"] for s in STAGE_NAMES]
            ax_r.plot(x_s, vals, marker=mk, linewidth=2.0, color=col, label=f"{r_dom['domain']} ({r_dom['dataset']})")
        ax_r.set_xticks(x_s)
        ax_r.set_xticklabels(short_stages)
        ax_r.set_ylabel(ylabel)
        ax_r.set_title(title)
        if col_idx == 0:
            ax_r.legend(fontsize=7.8, frameon=True)
        ax_r.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out_dir = Path(OUTPUT_DIR)
    synthetic = run_synthetic_decomposition()
    real_res = run_real_waterfall(out_dir / "journal_results.json")
    fard_synth = run_fard_large_sample_verification()

    out_json = out_dir / "bias_decomposition_results.json"
    out_md = out_dir / "bias_decomposition_theory_and_results.md"
    out_fig = out_dir / "fig6_bias_decomposition.png"

    out_json.write_text(
        json.dumps(
            {"synthetic_regimes": synthetic, "real_waterfall": real_res, "fard_large_sample": fard_synth},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    _write_markdown(synthetic, real_res, fard_synth, out_md)
    _plot_fig6(synthetic, real_res, out_fig)
    print(f"Saved bias decomposition JSON: {out_json}")
    print(f"Saved bias decomposition MD: {out_md}")
    print(f"Saved bias decomposition Figure: {out_fig}")


if __name__ == "__main__":
    main()
