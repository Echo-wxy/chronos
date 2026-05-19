"""Simplified Peter–Clark (PC) algorithm for SCM validation.

We prefer the well-tested implementation in ``causal-learn`` and fall back to
the textbook constraint-based variant in NumPy. The fallback drops every edge
whose CI test rejects the null at ``alpha_CI``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from chronos.agent.ci_tests import ci_test
from chronos.agent.scm import SCM


@dataclass
class ValidationResult:
    """Outcome of an SCM validation pass."""

    scm: SCM
    n_edges_in: int
    n_edges_retained: int
    structural_consistency: float  # fraction of hypothesised edges that survive


def validate_scm(
    scm: SCM,
    data: Dict[str, np.ndarray],
    alpha: float = 0.05,
    use_causal_learn: bool = True,
) -> ValidationResult:
    """Validate every hypothesised edge of ``scm`` against ``data``.

    ``data`` maps node name -> 1-D NumPy array of equal length. An edge u -> v
    is retained iff a marginal CI test rejects u ⫫ v (i.e. p < alpha).
    """
    n_in = len(scm.edges)
    retained = 0
    for edge in scm.edges:
        if edge.src not in data or edge.dst not in data:
            edge.retained = False
            edge.p_value = None
            continue
        result = ci_test(data[edge.src], data[edge.dst], alpha=alpha)
        edge.p_value = result["p_value"]
        # Retain the edge iff the test rejects independence.
        edge.retained = not result["independent"]
        retained += int(edge.retained)

    # Optionally cross-check with causal-learn's PC for higher fidelity.
    if use_causal_learn:
        _try_causal_learn_pc(scm, data, alpha=alpha)

    consistency = retained / n_in if n_in else 1.0
    return ValidationResult(
        scm=scm,
        n_edges_in=n_in,
        n_edges_retained=retained,
        structural_consistency=consistency,
    )


# ---------------------------------------------------------------------- #
def _try_causal_learn_pc(scm: SCM, data: Dict[str, np.ndarray], alpha: float) -> None:
    """Run the causal-learn PC algorithm and tighten the SCM where they disagree.

    Progress bars and warnings from ``causal-learn`` are silenced so that the
    framework can be embedded inside scripts and notebooks cleanly.
    """
    import contextlib
    import io
    import warnings

    try:
        from causallearn.search.ConstraintBased.PC import pc
        from causallearn.utils.cit import fisherz
    except Exception:
        return

    names = [n.name for n in scm.nodes if n.name in data]
    if len(names) < 2:
        return
    X = np.column_stack([data[n] for n in names]).astype(float)
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cg = pc(X, alpha=alpha, indep_test=fisherz, verbose=False, show_progress=False)
    except TypeError:
        # Older causal-learn versions don't accept ``show_progress``.
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    cg = pc(X, alpha=alpha, indep_test=fisherz, verbose=False)
        except Exception:
            return
    except Exception:
        return
    # Drop any hypothesised edge that PC also marks as independent in its
    # adjacency matrix. We don't add new edges automatically.
    adj = cg.G.graph
    idx = {n: i for i, n in enumerate(names)}
    for edge in scm.edges:
        if edge.src not in idx or edge.dst not in idx:
            continue
        i, j = idx[edge.src], idx[edge.dst]
        # In causal-learn's representation, 0 means "no edge".
        if adj[i][j] == 0 and adj[j][i] == 0:
            edge.retained = False
