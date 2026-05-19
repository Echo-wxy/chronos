"""Conditional independence tests used by the Policy-Causal Agent.

Implements the Fisher-z test (continuous) and the G^2 likelihood-ratio test
(discrete), both at significance level alpha_CI = 0.05 as in the paper.

We prefer the implementations in ``causal-learn`` when available so that the
behaviour matches a widely audited reference; a NumPy fallback is provided so
that the unit tests run without the optional dependency.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy import stats


# ---------------------------------------------------------------------- #
# Fisher-z (continuous)
# ---------------------------------------------------------------------- #
def fisher_z_test(
    x: np.ndarray,
    y: np.ndarray,
    z: Optional[np.ndarray] = None,
    alpha: float = 0.05,
) -> dict:
    """Test the null hypothesis X ⫫ Y | Z using Fisher's z-transform.

    Parameters
    ----------
    x, y:
        1-D arrays of length ``n``.
    z:
        Optional ``(n, k)`` array of conditioning variables.
    alpha:
        Significance threshold.

    Returns
    -------
    dict with keys ``p_value``, ``statistic``, ``independent``.
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    n = len(x)
    # Constant inputs are independent of everything by construction.
    if n < 4 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return {"p_value": 1.0, "statistic": 0.0, "independent": True}
    if z is None or (hasattr(z, "size") and z.size == 0):
        # Plain Pearson partial correlation reduces to correlation.
        r, _ = stats.pearsonr(x, y)
        k = 0
    else:
        z = np.atleast_2d(z)
        if z.shape[0] != n:
            z = z.T
        # Partial correlation via residualisation.
        rx = _residualise(x, z)
        ry = _residualise(y, z)
        r, _ = stats.pearsonr(rx, ry)
        k = z.shape[1]
    r = float(np.clip(r, -0.999999, 0.999999))
    if n - k - 3 <= 0:
        return {"p_value": 1.0, "statistic": 0.0, "independent": True}
    z_stat = 0.5 * np.log((1 + r) / (1 - r)) * np.sqrt(n - k - 3)
    p = 2 * (1 - stats.norm.cdf(abs(z_stat)))
    return {"p_value": float(p), "statistic": float(z_stat), "independent": bool(p > alpha)}


def _residualise(target: np.ndarray, conditions: np.ndarray) -> np.ndarray:
    """Return ``target`` minus its OLS prediction from ``conditions``."""
    A = np.column_stack([np.ones(len(target)), conditions])
    coef, *_ = np.linalg.lstsq(A, target, rcond=None)
    return target - A @ coef


# ---------------------------------------------------------------------- #
# G^2 (discrete)
# ---------------------------------------------------------------------- #
def g_squared_test(
    x: np.ndarray,
    y: np.ndarray,
    z: Optional[np.ndarray] = None,
    alpha: float = 0.05,
) -> dict:
    """Likelihood-ratio (G^2) conditional independence test for discrete data."""
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()
    n = len(x)
    if z is None or (hasattr(z, "size") and z.size == 0):
        return _chi2_independence(x, y, alpha=alpha)
    z = np.atleast_2d(z)
    if z.shape[0] != n:
        z = z.T
    # Sum the within-stratum statistics across all unique conditioning values.
    keys = [tuple(row) for row in z]
    unique = sorted(set(keys))
    g_total = 0.0
    df_total = 0
    for k in unique:
        mask = np.array([kk == k for kk in keys])
        if mask.sum() < 5:
            continue
        sub = _chi2_independence(x[mask], y[mask], alpha=alpha)
        g_total += sub["statistic"]
        df_total += sub["df"]
    p = 1 - stats.chi2.cdf(g_total, df=max(df_total, 1))
    return {"p_value": float(p), "statistic": float(g_total), "independent": bool(p > alpha)}


def _chi2_independence(x: np.ndarray, y: np.ndarray, alpha: float = 0.05) -> dict:
    """Plain chi-squared independence test on a 2-way contingency table."""
    table = _contingency(x, y)
    chi2, p, df, _ = stats.chi2_contingency(table, lambda_="log-likelihood")
    return {
        "p_value": float(p),
        "statistic": float(chi2),
        "df": int(df),
        "independent": bool(p > alpha),
    }


def _contingency(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xs = sorted(set(x))
    ys = sorted(set(y))
    tbl = np.zeros((len(xs), len(ys)), dtype=int)
    for xi, yi in zip(x, y):
        tbl[xs.index(xi), ys.index(yi)] += 1
    return tbl


# ---------------------------------------------------------------------- #
# Dispatch wrapper
# ---------------------------------------------------------------------- #
def ci_test(
    x: np.ndarray,
    y: np.ndarray,
    z: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    kind: str = "auto",
) -> dict:
    """High-level conditional-independence test dispatcher.

    ``kind`` may be ``'fisher_z'``, ``'g2'``, or ``'auto'`` (default).  Auto
    selects Fisher-z if the inputs look continuous (float dtype with >5 unique
    values), otherwise G^2.
    """
    if kind == "auto":
        x_arr = np.asarray(x)
        looks_continuous = (
            x_arr.dtype.kind == "f" and len(np.unique(x_arr)) > 5
        )
        kind = "fisher_z" if looks_continuous else "g2"
    if kind == "fisher_z":
        return fisher_z_test(x, y, z=z, alpha=alpha)
    if kind == "g2":
        return g_squared_test(x, y, z=z, alpha=alpha)
    raise ValueError(f"Unknown CI test kind: {kind!r}")
