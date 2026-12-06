"""Core HiRisk-IDEA components."""

from .conformal_gate import (
    ErrorScoredConformalGate,
    MondrianConformalGate,
    SplitConformalGate,
    compute_aurc,
    compute_aurc_from_conf,
)
from .em_calibrator import IDEACalibrator, fit_global_monotonic_calibration
from .fard import (
    compute_epistemic_confidence,
    compute_laplace_fisher_variance,
    compute_threshold_aligned_confidence,
    empirical_bernstein_ucb,
    estimate_teacher_oof_variance,
    fit_error_prob_confidence_oof,
    paired_clt_ucb,
    predict_error_prob_confidence,
    sample_wise_fisher_weights,
    select_epistemic_lambda_oof,
    select_risk_controlled_gamma,
)
from .intervention import (
    aligned_fairness_debias_intervention,
    direct_zero_intervention,
    measure_counterfactual_flip_diff,
    orthogonal_proxy_debias_intervention,
    select_shared_threshold,
    soft_fairness_debias_intervention,
    threshold_slope_intervention,
)
from .sampler import collect_llm_verbal_ratings, correlated_sample_indices

__all__ = [
    "ErrorScoredConformalGate",
    "IDEACalibrator",
    "MondrianConformalGate",
    "SplitConformalGate",
    "aligned_fairness_debias_intervention",
    "collect_llm_verbal_ratings",
    "compute_aurc",
    "compute_aurc_from_conf",
    "compute_epistemic_confidence",
    "compute_laplace_fisher_variance",
    "compute_threshold_aligned_confidence",
    "correlated_sample_indices",
    "direct_zero_intervention",
    "empirical_bernstein_ucb",
    "estimate_teacher_oof_variance",
    "fit_error_prob_confidence_oof",
    "fit_global_monotonic_calibration",
    "measure_counterfactual_flip_diff",
    "orthogonal_proxy_debias_intervention",
    "paired_clt_ucb",
    "predict_error_prob_confidence",
    "sample_wise_fisher_weights",
    "select_epistemic_lambda_oof",
    "select_risk_controlled_gamma",
    "select_shared_threshold",
    "soft_fairness_debias_intervention",
    "threshold_slope_intervention",
]
