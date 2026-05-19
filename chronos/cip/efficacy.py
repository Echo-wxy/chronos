"""Causal efficacy Γ(A).

    Γ(A) = (1/|Q|) Σ_{E_q in Q}  τ̂(E_q) · Aff(E_A*, E_q)

τ̂(E_q) is the Conditional Average Treatment Effect (CATE) of the Chronos-tuned
algorithm relative to the original, estimated via a regression adjustment on
the fused environment embeddings ``V*(E_q)``. Under deterministic treatment
assignment (every algorithm-environment pair is evaluated under both arms),
the propensity score is degenerate and the doubly-robust estimator collapses
to the outcome-model regression — exactly what we implement here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import LeaveOneOut


@dataclass
class CATEFit:
    """Per-environment CATE estimates."""

    env_keys: Sequence[str]
    cate: np.ndarray   # shape (n_env,)


def estimate_cate(
    env_keys: Sequence[str],
    embeddings: np.ndarray,
    y_treated: np.ndarray,
    y_control: np.ndarray,
) -> CATEFit:
    """Estimate τ̂(E_q) for every environment.

    Parameters
    ----------
    env_keys:
        Names of the environments (length ``n``).
    embeddings:
        Fused environment embeddings ``V*(E_q)``, shape ``(n, d)``.
    y_treated:
        Performance of the Chronos-tuned algorithm in each environment.
    y_control:
        Performance of the original algorithm in each environment.
    """
    diff = np.asarray(y_treated, dtype=float) - np.asarray(y_control, dtype=float)
    n = len(env_keys)
    if n <= 1:
        return CATEFit(env_keys=env_keys, cate=diff)
    # Regression-adjusted estimator with LOO cross-validation guarding overfitting.
    cate_hat = np.zeros(n)
    loo = LeaveOneOut()
    for train_idx, test_idx in loo.split(embeddings):
        if len(train_idx) < 2:
            cate_hat[test_idx] = diff[test_idx]
            continue
        model = GradientBoostingRegressor(n_estimators=50, max_depth=3, random_state=0)
        model.fit(embeddings[train_idx], diff[train_idx])
        cate_hat[test_idx] = model.predict(embeddings[test_idx])
    return CATEFit(env_keys=env_keys, cate=cate_hat)


# ---------------------------------------------------------------------- #
def causal_efficacy(
    cate_fit: CATEFit,
    affinity_vec: np.ndarray,
) -> float:
    """Affinity-weighted mean of the CATE estimates.

    ``affinity_vec[i]`` is the cosine similarity between the target causal
    context ``E_A*`` and test environment ``E_q[i]``.
    """
    cate = np.asarray(cate_fit.cate)
    aff = np.asarray(affinity_vec)
    if cate.size == 0:
        return 0.0
    return float(np.mean(cate * aff))
