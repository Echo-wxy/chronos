"""Generalization robustness Ω(A) and social cost adjustment Θ(A, E_A*).

Both terms are scalars in (0, 1].

    Ω(A) = exp( -λ · Var_{E_q in Q}[ τ̂(E_q) ] )
    Θ(A, E_A*) = exp( -β_R · ΔR - β_F · ΔF )

ΔR is normalised inference-latency overhead; ΔF is the coefficient of
variation of per-user QoE (a proxy for fairness deviation).
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

from chronos.cip.efficacy import CATEFit


def robustness(cate_fit: CATEFit, lam: float = 1.0) -> float:
    """Ω(A) — exponentiated negative variance of the CATE."""
    cate = np.asarray(cate_fit.cate, dtype=float)
    if cate.size <= 1:
        return 1.0
    var = float(np.var(cate))
    return float(np.exp(-float(lam) * var))


# ---------------------------------------------------------------------- #
def cost_adjustment(
    delta_resource: float,
    delta_fairness: float,
    beta_resource: float = 1.0,
    beta_fairness: float = 1.0,
) -> float:
    """Θ — exponentiated negative weighted penalty for resource and fairness costs.

    Both penalties are expected to be non-negative; zero penalty yields Θ = 1.
    """
    dr = max(0.0, float(delta_resource))
    df = max(0.0, float(delta_fairness))
    return float(np.exp(-beta_resource * dr - beta_fairness * df))


def per_user_fairness_cv(qoe_per_user: Iterable[float]) -> float:
    """Coefficient of variation of per-user QoE — a simple fairness proxy."""
    arr = np.asarray(list(qoe_per_user), dtype=float)
    if arr.size == 0 or arr.mean() == 0:
        return 0.0
    return float(arr.std() / abs(arr.mean()))
