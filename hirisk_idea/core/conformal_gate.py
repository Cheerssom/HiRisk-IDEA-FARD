"""Split Conformal Prediction uncertainty abstention gate (Upgrade 3)."""

from __future__ import annotations

import numpy as np
from scipy.special import expit as sigmoid
from scipy.special import logit
from sklearn.linear_model import LogisticRegression


def compute_aurc_from_conf(y_true: np.ndarray, y_pred: np.ndarray, conf: np.ndarray) -> float:
    """Compute AURC given discrete predictions y_pred and confidence scores conf."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    conf = np.asarray(conf, dtype=float)
    errors = (y_pred != y_true).astype(float)
    order = np.argsort(-conf)
    sorted_errors = errors[order]
    n = len(sorted_errors)
    if n == 0:
        return 0.0
    cum_errors = np.cumsum(sorted_errors)
    coverages = np.arange(1, n + 1) / n
    risks = cum_errors / np.arange(1, n + 1)
    return float(np.trapezoid(risks, coverages) if hasattr(np, "trapezoid") else np.trapz(risks, coverages))


def compute_aurc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    confidence_scores: np.ndarray | None = None,
) -> float:
    """Compute Area Under the Risk-Coverage Curve (lower is better)."""
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    conf = (
        np.maximum(y_prob, 1.0 - y_prob)
        if confidence_scores is None
        else np.asarray(confidence_scores, dtype=float)
    )
    return compute_aurc_from_conf(y_true, y_pred, conf)


def _class_nonconformity_scores(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute unified class nonconformity scores (score_0, score_1) = (p, 1 - p) on clipped probs."""
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    return p, 1.0 - p


def _finite_sample_conformal_q(scores: np.ndarray, alpha: float) -> float:
    """Return exact finite-sample ceil((n+1)(1-alpha))-th order statistic, or inf if out of bounds."""
    n_cal = len(scores)
    if n_cal == 0:
        return float("inf")
    sorted_scores = np.sort(scores)
    k = int(np.ceil((n_cal + 1) * (1.0 - alpha)))
    if k > n_cal:
        return float("inf")
    return float(sorted_scores[max(0, k - 1)])


class SplitConformalGate:
    """Finite-sample Split Conformal abstention gate for high-risk Human-in-the-loop deferral."""

    def __init__(self, alpha: float = 0.10) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = float(alpha)
        self.q_hat: float | None = None
        self.n_cal_: int | None = None

    def fit(self, probs_cal: np.ndarray, y_cal: np.ndarray) -> "SplitConformalGate":
        """Calibrate nonconformity score threshold on a held-out calibration split."""
        y_cal = np.asarray(y_cal, dtype=int)
        n_cal = len(y_cal)
        if n_cal == 0:
            raise ValueError("Calibration split is empty.")

        self.n_cal_ = int(n_cal)
        score_0, score_1 = _class_nonconformity_scores(probs_cal)
        self.q_hat = _finite_sample_conformal_q(np.where(y_cal == 1, score_1, score_0), self.alpha)
        return self

    def predict_sets(self, probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (prediction_sets shape [n, 2], abstain_mask shape [n])."""
        if self.q_hat is None:
            raise RuntimeError("SplitConformalGate must be fitted before predict_sets().")
        score_0, score_1 = _class_nonconformity_scores(probs)
        inc_0 = score_0 <= self.q_hat
        inc_1 = score_1 <= self.q_hat
        pred_sets = np.stack([inc_0, inc_1], axis=1)
        set_sizes = pred_sets.sum(axis=1)
        abstain_mask = set_sizes != 1
        return pred_sets, abstain_mask

    def evaluate(self, probs_test: np.ndarray, y_test: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
        """Evaluate marginal set coverage, abstention rate, and selective accuracy/error."""
        y_test = np.asarray(y_test, dtype=int)
        probs_test = np.asarray(probs_test, dtype=float)
        pred_sets, abstain_mask = self.predict_sets(probs_test)

        # Marginal coverage of true label inside conformal prediction set
        true_covered = np.array([bool(pred_sets[i, y_test[i]]) for i in range(len(y_test))], dtype=float)
        coverage = float(np.mean(true_covered))
        miscoverage_count = float(np.sum(true_covered == 0.0))
        abstain_rate = float(np.mean(abstain_mask))
        accepted_mask = ~abstain_mask
        accepted_rate = float(np.mean(accepted_mask))

        y_pred_all = (probs_test >= threshold).astype(int)
        base_acc = float(np.mean(y_pred_all == y_test))

        if np.any(accepted_mask):
            # Singleton set prediction vs t* deployed-threshold prediction on identical accepted subset
            sel_pred = pred_sets[accepted_mask, 1].astype(int)
            selective_acc = float(np.mean(sel_pred == y_test[accepted_mask]))
            selective_acc_at_t = float(np.mean(y_pred_all[accepted_mask] == y_test[accepted_mask]))
            selective_err = 1.0 - selective_acc
        else:
            selective_acc = float("nan")
            selective_acc_at_t = float("nan")
            selective_err = float("nan")

        q_val = float(self.q_hat) if self.q_hat is not None and np.isfinite(self.q_hat) else 1.0
        return {
            "alpha": self.alpha,
            "q_hat": q_val,
            "n_cal": float(self.n_cal_ or 0),
            "n_test": float(len(y_test)),
            "miscoverage_count": miscoverage_count,
            "conformal_coverage": coverage,
            "abstain_rate": abstain_rate,
            "accepted_rate": accepted_rate,
            "base_accuracy": base_acc,
            "selective_accuracy": selective_acc,
            "selective_accuracy_at_threshold": selective_acc_at_t,
            "selective_error": selective_err,
            "aurc": compute_aurc(y_test, probs_test, threshold=threshold),
        }


class MondrianConformalGate:
    """Subgroup-conditional (Mondrian) Split Conformal gate with optional blind worst-group mode."""

    def __init__(self, alpha: float = 0.10, blind_mode: bool = False) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = float(alpha)
        self.blind_mode = bool(blind_mode)
        self.group_q_: dict[int, float] = {}
        self.blind_q_: float = float("inf")

    def fit(self, probs_cal: np.ndarray, y_cal: np.ndarray, groups_cal: np.ndarray) -> "MondrianConformalGate":
        """Calibrate finite-sample quantile separately inside each sensitive group g in {0, 1}."""
        y_cal = np.asarray(y_cal, dtype=int)
        g_cal = np.asarray(groups_cal, dtype=int)
        score_0, score_1 = _class_nonconformity_scores(probs_cal)
        scores_true = np.where(y_cal == 1, score_1, score_0)

        self.group_q_ = {}
        for g in (0, 1):
            mask = g_cal == g
            self.group_q_[g] = _finite_sample_conformal_q(scores_true[mask], self.alpha)
        self.blind_q_ = max(self.group_q_.values()) if self.group_q_ else float("inf")
        return self

    def predict_sets(self, probs: np.ndarray, groups: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return (prediction_sets shape [n, 2], abstain_mask shape [n])."""
        if not self.group_q_:
            raise RuntimeError("MondrianConformalGate must be fitted before predict_sets().")
        score_0, score_1 = _class_nonconformity_scores(probs)
        if self.blind_mode or groups is None:
            q_vec = np.full(len(score_0), self.blind_q_, dtype=float)
        else:
            g_arr = np.asarray(groups, dtype=int)
            q_vec = np.where(g_arr == 1, self.group_q_[1], self.group_q_[0])

        inc_0 = score_0 <= q_vec
        inc_1 = score_1 <= q_vec
        pred_sets = np.stack([inc_0, inc_1], axis=1)
        abstain_mask = pred_sets.sum(axis=1) != 1
        return pred_sets, abstain_mask

    def evaluate(
        self,
        probs_test: np.ndarray,
        y_test: np.ndarray,
        groups_test: np.ndarray,
        threshold: float = 0.5,
    ) -> dict[str, float]:
        """Evaluate overall and per-group conformal coverage, abstention rate, and selective accuracy."""
        y_test = np.asarray(y_test, dtype=int)
        probs_test = np.asarray(probs_test, dtype=float)
        g_test = np.asarray(groups_test, dtype=int)
        pred_sets, abstain_mask = self.predict_sets(probs_test, None if self.blind_mode else g_test)

        true_covered = np.array([bool(pred_sets[i, y_test[i]]) for i in range(len(y_test))], dtype=float)
        accepted_mask = ~abstain_mask
        y_pred_all = (probs_test >= threshold).astype(int)

        if np.any(accepted_mask):
            sel_acc = float(np.mean(pred_sets[accepted_mask, 1].astype(int) == y_test[accepted_mask]))
            sel_acc_t = float(np.mean(y_pred_all[accepted_mask] == y_test[accepted_mask]))
        else:
            sel_acc = float("nan")
            sel_acc_t = float("nan")

        m0 = g_test == 0
        m1 = g_test == 1
        g0_cov = float(np.mean(true_covered[m0])) if np.any(m0) else float("nan")
        g1_cov = float(np.mean(true_covered[m1])) if np.any(m1) else float("nan")
        g0_abst = float(np.mean(abstain_mask[m0])) if np.any(m0) else float("nan")
        g1_abst = float(np.mean(abstain_mask[m1])) if np.any(m1) else float("nan")
        cov_gap = abs(g1_cov - g0_cov) if (np.isfinite(g0_cov) and np.isfinite(g1_cov)) else float("nan")

        return {
            "alpha": self.alpha,
            "conformal_coverage": float(np.mean(true_covered)),
            "abstain_rate": float(np.mean(abstain_mask)),
            "accepted_rate": float(np.mean(accepted_mask)),
            "base_accuracy": float(np.mean(y_pred_all == y_test)),
            "selective_accuracy": sel_acc,
            "selective_accuracy_at_threshold": sel_acc_t,
            "selective_error": (1.0 - sel_acc) if np.isfinite(sel_acc) else float("nan"),
            "g0_coverage": g0_cov,
            "g1_coverage": g1_cov,
            "group_coverage_gap": cov_gap,
            "g0_abstain_rate": g0_abst,
            "g1_abstain_rate": g1_abst,
        }


class ErrorScoredConformalGate:
    """Asymmetric Split Conformal gate using OOF error probability u(x) aligned to deployed h(x)."""

    def __init__(self, alpha: float = 0.10) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = float(alpha)
        self.cal_a_: float = 1.0
        self.cal_b_: float = 0.0
        self.threshold_: float = 0.5
        self.logit_boundary_: float = 0.0
        self._err_clf: LogisticRegression | None = None
        self._const_err: float = 0.25
        self.q_hat: float | None = None
        self.n_cal_: int | None = None

    def fit_error_model(
        self,
        oof_logits: np.ndarray,
        y_tr: np.ndarray,
        cal_a: float,
        cal_b: float,
        threshold: float,
    ) -> "ErrorScoredConformalGate":
        """Fit lightweight error estimator u(x) = P(h(x) != y | |z-c|, h(x)) strictly inside training OOF."""
        z_oof = np.asarray(oof_logits, dtype=float)
        y_arr = np.asarray(y_tr, dtype=int)
        self.cal_a_ = float(cal_a)
        self.cal_b_ = float(cal_b)
        self.threshold_ = float(threshold)
        t_clip = float(np.clip(self.threshold_, 1e-6, 1.0 - 1e-6))
        self.logit_boundary_ = (float(logit(t_clip)) - self.cal_b_) / max(self.cal_a_, 1e-8)

        p_oof = sigmoid(self.cal_a_ * z_oof + self.cal_b_)
        h_oof = (p_oof >= self.threshold_).astype(int)
        err_oof = (h_oof != y_arr).astype(int)

        if len(np.unique(err_oof)) < 2:
            self._err_clf = None
            self._const_err = float(np.clip(np.mean(err_oof), 1e-4, 1.0 - 1e-4))
        else:
            feats = np.column_stack([np.abs(z_oof - self.logit_boundary_), h_oof.astype(float)])
            self._err_clf = LogisticRegression(C=1.0, max_iter=500).fit(feats, err_oof)
        return self

    def _predict_u_and_h(self, logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = np.asarray(logits, dtype=float)
        p = sigmoid(self.cal_a_ * z + self.cal_b_)
        h = (p >= self.threshold_).astype(int)
        if self._err_clf is None:
            u = np.full(len(z), self._const_err, dtype=float)
        else:
            feats = np.column_stack([np.abs(z - self.logit_boundary_), h.astype(float)])
            u = np.clip(self._err_clf.predict_proba(feats)[:, 1], 1e-6, 1.0 - 1e-6)
        return u, h

    def fit_conformal(self, logits_cal: np.ndarray, y_cal: np.ndarray) -> "ErrorScoredConformalGate":
        """Calibrate conformal quantile on asymmetric scores s(x, h(x))=0, s(x, 1-h(x))=1-u(x)."""
        y_arr = np.asarray(y_cal, dtype=int)
        if len(y_arr) == 0:
            raise ValueError("Calibration split is empty.")
        u_cal, h_cal = self._predict_u_and_h(logits_cal)
        scores_true = np.where(y_arr == h_cal, 0.0, 1.0 - u_cal)
        self.n_cal_ = int(len(y_arr))
        self.q_hat = _finite_sample_conformal_q(scores_true, self.alpha)
        return self

    def predict_sets(self, logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (prediction_sets shape [n, 2], abstain_mask shape [n])."""
        if self.q_hat is None:
            raise RuntimeError("ErrorScoredConformalGate must be fitted via fit_conformal() first.")
        u, h = self._predict_u_and_h(logits)
        score_0 = np.where(h == 0, 0.0, 1.0 - u)
        score_1 = np.where(h == 1, 0.0, 1.0 - u)
        pred_sets = np.stack([score_0 <= self.q_hat, score_1 <= self.q_hat], axis=1)
        abstain_mask = pred_sets.sum(axis=1) != 1
        return pred_sets, abstain_mask

    def evaluate(self, logits_test: np.ndarray, y_test: np.ndarray) -> dict[str, float]:
        """Evaluate coverage, abstention, selective accuracy, and error-ranked AURC."""
        y_arr = np.asarray(y_test, dtype=int)
        u_te, h_te = self._predict_u_and_h(logits_test)
        pred_sets, abstain_mask = self.predict_sets(logits_test)
        true_covered = np.array([bool(pred_sets[i, y_arr[i]]) for i in range(len(y_arr))], dtype=float)
        accepted_mask = ~abstain_mask

        if np.any(accepted_mask):
            sel_acc = float(np.mean(h_te[accepted_mask] == y_arr[accepted_mask]))
        else:
            sel_acc = float("nan")

        return {
            "alpha": self.alpha,
            "conformal_coverage": float(np.mean(true_covered)),
            "abstain_rate": float(np.mean(abstain_mask)),
            "accepted_rate": float(np.mean(accepted_mask)),
            "base_accuracy": float(np.mean(h_te == y_arr)),
            "selective_accuracy": sel_acc,
            "selective_error": (1.0 - sel_acc) if np.isfinite(sel_acc) else float("nan"),
            "aurc_error_ranked": compute_aurc_from_conf(y_arr, h_te, 1.0 - u_te),
        }
