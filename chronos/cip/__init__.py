"""Causal Improvement Potential — Γ, Ω, Θ, Ψ, and the Shapley decomposition."""
from chronos.cip.decompose import GammaModeMatrix, decompose_psi, shapley_decompose
from chronos.cip.efficacy import CATEFit, causal_efficacy, estimate_cate
from chronos.cip.robustness import cost_adjustment, per_user_fairness_cv, robustness
from chronos.cip.score import CIPReport, composite_cip

__all__ = [
    "CATEFit",
    "CIPReport",
    "GammaModeMatrix",
    "causal_efficacy",
    "composite_cip",
    "cost_adjustment",
    "decompose_psi",
    "estimate_cate",
    "per_user_fairness_cv",
    "robustness",
    "shapley_decompose",
]
