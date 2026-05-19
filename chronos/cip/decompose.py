"""Decompose Ψ(A) into parametric vs structural sub-scores.

Section "Decomposed Potential Metrics" in the paper.

The decomposition uses the Shapley-value approach across the four modes
{neither, parametric only, structural only, both} and is exact under the
``efficiency`` axiom: Γ_param + Γ_struct = Γ.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from typing import Dict, Tuple

import numpy as np


@dataclass
class GammaModeMatrix:
    """Causal-efficacy values measured under each combination of optimisation modes."""

    none: float       # Γ when neither parametric nor structural opt is applied
    param: float      # Γ when only parametric (Bayesian) optimisation is applied
    struct: float     # Γ when only structural (causal-logic) modification is applied
    both: float       # Γ when both are applied


def shapley_decompose(matrix: GammaModeMatrix) -> Tuple[float, float]:
    """Return (Γ_param, Γ_struct) via the canonical 2-player Shapley value.

    With two contributors (parametric, structural), there are 2! = 2 orderings:
        order (param, struct):  param's marginal = v({param}) - v({})
                                struct's marginal = v({param, struct}) - v({param})
        order (struct, param):  struct's marginal = v({struct}) - v({})
                                param's marginal  = v({param, struct}) - v({struct})
    The Shapley value averages each player's marginal across orderings.
    """
    v_none = matrix.none
    v_param = matrix.param
    v_struct = matrix.struct
    v_both = matrix.both
    phi_param = 0.5 * ((v_param - v_none) + (v_both - v_struct))
    phi_struct = 0.5 * ((v_struct - v_none) + (v_both - v_param))
    return float(phi_param), float(phi_struct)


def decompose_psi(
    matrix: GammaModeMatrix,
    omega: float,
    theta: float,
) -> Dict[str, float]:
    """Return a dict with ``gamma_param``, ``gamma_struct``, ``psi_param``, ``psi_struct``."""
    gamma_param, gamma_struct = shapley_decompose(matrix)
    return {
        "gamma_param": gamma_param,
        "gamma_struct": gamma_struct,
        "psi_param": max(0.0, gamma_param) * omega * theta,
        "psi_struct": max(0.0, gamma_struct) * omega * theta,
    }
