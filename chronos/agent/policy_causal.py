"""Policy-Causal Agent (PCA): the heart of Chronos.

The agent alternates between:

1. **Hypothesis generation** — ask the LLM for an SCM linking algorithm
   parameters, environment context, and outcomes.
2. **Causal validation** — run conditional-independence tests on the algorithm's
   execution log to keep or drop each edge of the hypothesised SCM.
3. **Theory-informed modification** — propose a code-level edit that targets
   the strongest validated causal pathway.

Section "Interactive Causal-Guided Algorithm Evolution" in the paper.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from chronos.agent.llm import LLM, MockLLM
from chronos.agent.pc_algorithm import ValidationResult, validate_scm
from chronos.agent.scm import SCM


@dataclass
class AgentTrace:
    """One full loop iteration: hypothesis -> validation -> modification."""

    iteration: int
    scm: SCM
    validation: ValidationResult
    modification: Dict


@dataclass
class PolicyCausalConfig:
    """Hyperparameters of the Policy-Causal Agent."""

    causal_discovery_budget: int = 3       # B_c: number of SCM hypotheses to test
    experimental_budget: int = 5           # B_e: number of env interactions per iter
    alpha_ci: float = 0.05                 # CI test significance
    ensemble_size: int = 3                 # majority-voting size at each call
    max_iterations: int = 3                # PCA refinement steps
    use_validation: bool = True            # set False for the -Val ablation


class PolicyCausalAgent:
    """Closed-loop SCM-driven algorithm refinement."""

    def __init__(self, llm: Optional[LLM] = None, config: Optional[PolicyCausalConfig] = None) -> None:
        self.llm = llm if llm is not None else MockLLM()
        self.config = config or PolicyCausalConfig()
        self.history: List[AgentTrace] = []

    # ------------------------------------------------------------------ #
    def _ensemble_scm(
        self,
        algo_name: str,
        domain: str,
        metrics_summary: str,
        env_hint: str,
    ) -> SCM:
        """Majority-vote across ``ensemble_size`` SCM proposals.

        We score each candidate by its structural-consistency proxy: the count
        of unique edges it shares with the other proposals. The winning SCM is
        the one with the largest such overlap.
        """
        candidates: List[SCM] = []
        edge_counter: Counter = Counter()
        for _ in range(max(1, self.config.ensemble_size)):
            spec = self.llm.generate_scm(algo_name, domain, metrics_summary, env_hint)
            scm = SCM.from_dict(spec)
            candidates.append(scm)
            for e in scm.edges:
                edge_counter[(e.src, e.dst)] += 1

        def overlap(scm: SCM) -> int:
            return sum(edge_counter[(e.src, e.dst)] for e in scm.edges)

        return max(candidates, key=overlap)

    # ------------------------------------------------------------------ #
    def run(
        self,
        algo_name: str,
        domain: str,
        execution_log: Dict[str, np.ndarray],
        env_hint: str = "",
    ) -> List[AgentTrace]:
        """Run up to ``max_iterations`` of the hypothesise -> validate -> modify loop.

        Parameters
        ----------
        algo_name:
            Registered algorithm name (just used as context for the LLM).
        domain:
            Free-form domain string ("CartPole", "ABR", "Scheduling").
        execution_log:
            Mapping ``variable_name -> 1D array`` collected by running the
            algorithm in the target environment. Variable names should match
            those used in SCM nodes.
        env_hint:
            Short textual hint about the environment (e.g. trace summary).
        """
        self.history.clear()
        metrics_summary = _summarise_log(execution_log)

        for it in range(self.config.max_iterations):
            scm = self._ensemble_scm(algo_name, domain, metrics_summary, env_hint)
            if not scm.is_acyclic():
                # Drop edges that would create a cycle.
                scm = _make_acyclic(scm)

            if self.config.use_validation:
                validation = validate_scm(scm, execution_log, alpha=self.config.alpha_ci)
            else:
                # -Val ablation: skip CI tests, accept every hypothesised edge.
                for e in scm.edges:
                    e.retained = True
                validation = ValidationResult(
                    scm=scm, n_edges_in=len(scm.edges),
                    n_edges_retained=len(scm.edges), structural_consistency=1.0,
                )

            modification = self.llm.propose_modification(algo_name, scm.to_dot())
            self.history.append(AgentTrace(
                iteration=it, scm=scm, validation=validation, modification=modification,
            ))

            # Early exit if the validated SCM is empty: nothing left to target.
            if validation.n_edges_retained == 0:
                break
        return self.history


# ---------------------------------------------------------------------- #
def _summarise_log(log: Dict[str, np.ndarray]) -> str:
    """One-line text summary of an execution log, used inside LLM prompts."""
    parts = []
    for name, arr in log.items():
        if arr.size == 0:
            continue
        parts.append(f"{name}: mean={np.mean(arr):.3g}, std={np.std(arr):.3g}, n={arr.size}")
    return "; ".join(parts) if parts else "no log entries"


def _make_acyclic(scm: SCM) -> SCM:
    """Remove edges that introduce a cycle, preserving the rest."""
    import networkx as nx

    g = nx.DiGraph()
    g.add_nodes_from(n.name for n in scm.nodes)
    kept = []
    for e in scm.edges:
        g.add_edge(e.src, e.dst)
        if nx.is_directed_acyclic_graph(g):
            kept.append(e)
        else:
            g.remove_edge(e.src, e.dst)
            e.retained = False
    scm.edges = kept
    return scm
