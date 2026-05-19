"""Composite Causal Improvement Potential.

    Ψ(A) = Γ(A) · Ω(A) · Θ(A, E_A*)

The multiplicative structure is deliberate: zero robustness or zero cost
adjustment drives Ψ to zero regardless of efficacy, encoding the paper's
desideratum that fragile or expensive gains do not count as "improvement
potential".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chronos.cip.efficacy import CATEFit, causal_efficacy
from chronos.cip.robustness import cost_adjustment, robustness


@dataclass
class CIPReport:
    """Self-contained record of a CIP computation."""

    gamma: float
    omega: float
    theta: float
    psi: float
    psi_param: float = 0.0
    psi_struct: float = 0.0


def composite_cip(
    cate_fit: CATEFit,
    affinity_vec,
    *,
    lam: float = 1.0,
    delta_resource: float = 0.0,
    delta_fairness: float = 0.0,
    beta_resource: float = 1.0,
    beta_fairness: float = 1.0,
) -> CIPReport:
    """Compute Γ, Ω, Θ, and the composite Ψ for one algorithm."""
    gamma = causal_efficacy(cate_fit, affinity_vec)
    omega = robustness(cate_fit, lam=lam)
    theta = cost_adjustment(
        delta_resource, delta_fairness,
        beta_resource=beta_resource, beta_fairness=beta_fairness,
    )
    # Ψ uses max(Γ, 0) so it is a meaningful score even when the CATE is negative.
    psi = max(0.0, float(gamma)) * float(omega) * float(theta)
    return CIPReport(gamma=float(gamma), omega=float(omega), theta=float(theta), psi=psi)
