"""Crucible — the LLM-only baseline.

Reproduces the design described in §Experimental Setup: an LLM is asked to
propose a code modification, the modification is applied directly without
causal validation, and a Bayesian optimisation loop tunes the resulting
parameters. The key difference from Chronos is the absence of conditional
independence testing — making this baseline the natural counterpart to the
``-Val`` ablation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional

from chronos.agent.llm import LLM, MockLLM


@dataclass
class CrucibleConfig:
    bayesian_iters: int = 20
    reflection_steps: int = 3
    llm: Optional[LLM] = None


class Crucible:
    """LLM-as-evolutionary-operator baseline.

    Workflow per reflection step:

        1. Ask the LLM for a textual modification.
        2. Apply it to the algorithm (no CI validation).
        3. Run a placeholder Bayesian tune (we use a simple grid in the
           reference implementation — replace with scikit-optimize for
           production fidelity).
    """

    def __init__(self, config: Optional[CrucibleConfig] = None) -> None:
        self.config = config or CrucibleConfig()
        self.llm = self.config.llm or MockLLM()

    # ------------------------------------------------------------------ #
    def optimise(
        self,
        algo_cls,
        scorer: Callable,
        env,
        *,
        algo_name: str = "unknown",
    ) -> object:
        """Return a (potentially modified) algorithm instance."""
        instance = algo_cls()
        for _ in range(self.config.reflection_steps):
            spec = self.llm.propose_modification(algo_name, scm_dot="N/A")
            if hasattr(instance, "apply_modification"):
                instance.apply_modification(spec)
        # Cheap Bayesian-tuning stand-in.
        if hasattr(instance, "tune_parametric"):
            instance.tune_parametric()
        return instance


__all__ = ["Crucible", "CrucibleConfig"]
