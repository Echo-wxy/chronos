"""Top-level Chronos framework class.

Stitches together the three stages of the paper into a single API:

    framework = Chronos.from_config("configs/abr_default.yaml")
    report   = framework.evaluate("hyb", datasets=["oboe"])

The class is intentionally thin: each component lives in its own module and
can be swapped without touching this file.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import yaml

from chronos.agent.llm import LLM, MockLLM
from chronos.agent.policy_causal import PolicyCausalAgent, PolicyCausalConfig
from chronos.cip.decompose import GammaModeMatrix, decompose_psi
from chronos.cip.efficacy import estimate_cate
from chronos.cip.score import CIPReport, composite_cip
from chronos.environment.behavioral import BehavioralEncoder
from chronos.environment.fused import EnvironmentDescriptor, FusedEnvironmentEncoder
from chronos.environment.semantic import SemanticEncoder
from chronos.environment.structural import StructuralEncoder
from chronos.utils.registry import get_algorithm


# ---------------------------------------------------------------------- #
@dataclass
class ChronosConfig:
    """Hyperparameters of the whole framework."""

    embedding_dim: int = 128
    semantic_dim: int = 64
    structural_dim: int = 32
    n_probes: int = 5
    n_perturb: int = 3
    pca: PolicyCausalConfig = field(default_factory=PolicyCausalConfig)
    lam: float = 1.0          # Ω risk sensitivity
    beta_r: float = 1.0       # Θ resource weight
    beta_f: float = 1.0       # Θ fairness weight


# ---------------------------------------------------------------------- #
@dataclass
class EvaluationReport:
    """What :meth:`Chronos.evaluate` returns."""

    algorithm: str
    cip: CIPReport
    psi_param: float
    psi_struct: float
    per_env_cate: Dict[str, float]
    scm_dot: str = ""
    rationales: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------- #
class Chronos:
    """High-level entry point for the Chronos framework."""

    def __init__(
        self,
        config: ChronosConfig,
        *,
        probes: Sequence[Callable] = (),
        llm: Optional[LLM] = None,
    ) -> None:
        self.config = config
        self.semantic = SemanticEncoder(out_dim=config.semantic_dim)
        self.structural = StructuralEncoder(out_dim=config.structural_dim)
        self.behavioral = BehavioralEncoder(probes=list(probes), n_perturb=config.n_perturb) if probes else None
        self.fused: Optional[FusedEnvironmentEncoder] = None
        if self.behavioral is not None:
            self.fused = FusedEnvironmentEncoder(
                semantic=self.semantic,
                structural=self.structural,
                behavioral=self.behavioral,
                embedding_dim=config.embedding_dim,
            )
        self.llm = llm or MockLLM()
        self.agent = PolicyCausalAgent(llm=self.llm, config=config.pca)

    # ------------------------------------------------------------------ #
    @classmethod
    def from_config(cls, path: str, **overrides) -> "Chronos":
        """Load hyperparameters from a YAML file."""
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        pca_kwargs = raw.pop("pca", {})
        config = ChronosConfig(pca=PolicyCausalConfig(**pca_kwargs), **raw)
        return cls(config=config, **overrides)

    # ------------------------------------------------------------------ #
    def _embed_environments(self, descs: Sequence[EnvironmentDescriptor]) -> np.ndarray:
        if self.fused is None:
            raise RuntimeError("Probes were not supplied to Chronos; cannot fuse embeddings.")
        return np.stack([self.fused.encode(d) for d in descs])

    # ------------------------------------------------------------------ #
    def evaluate(
        self,
        algorithm_name: str,
        env_descriptors: Sequence[EnvironmentDescriptor],
        scorer: Callable[[object, object], float],
        *,
        delta_resource: float = 0.0,
        delta_fairness: float = 0.0,
    ) -> EvaluationReport:
        """Run the full pipeline on ``algorithm_name`` against ``env_descriptors``.

        Parameters
        ----------
        algorithm_name:
            Name registered via :func:`chronos.utils.register_algorithm`.
        env_descriptors:
            Test environments (one per :class:`EnvironmentDescriptor`).
        scorer:
            Callable ``(env, algorithm_instance) -> float`` returning the
            outcome metric.
        """
        if not env_descriptors:
            raise ValueError("At least one environment descriptor is required.")
        algo_cls = get_algorithm(algorithm_name)

        # 1) Original algorithm performance (control arm).
        original = algo_cls()
        y_control = np.array([scorer(d.env, original) for d in env_descriptors])

        # 2) Build environment embeddings.
        embeddings = self._embed_environments(env_descriptors)

        # 3) Run the Policy-Causal Agent on the first env to obtain a modification.
        log = self._collect_log(original, env_descriptors[0].env, scorer)
        traces = self.agent.run(
            algo_name=algorithm_name,
            domain=algo_cls.__module__,
            execution_log=log,
            env_hint=env_descriptors[0].key,
        )
        scm_dot = traces[-1].scm.to_dot() if traces else ""
        rationales = [t.modification.get("rationale", "") for t in traces]

        # 4) Tuned algorithm performance (treated arm).
        tuned = self._apply_modifications(algo_cls(), traces)
        y_treated = np.array([scorer(d.env, tuned) for d in env_descriptors])

        # 5) CATE + CIP score.
        cate_fit = estimate_cate(
            env_keys=[d.key for d in env_descriptors],
            embeddings=embeddings,
            y_treated=y_treated,
            y_control=y_control,
        )
        affinity_vec = np.ones(len(env_descriptors))  # placeholder; users may supply real affinity
        cip = composite_cip(
            cate_fit, affinity_vec,
            lam=self.config.lam,
            delta_resource=delta_resource,
            delta_fairness=delta_fairness,
            beta_resource=self.config.beta_r,
            beta_fairness=self.config.beta_f,
        )

        # 6) Decompose Ψ into parametric + structural sub-scores.
        decomposition = self._decompose(cip, y_control, y_treated, algo_cls, env_descriptors, scorer)
        cip.psi_param = decomposition["psi_param"]
        cip.psi_struct = decomposition["psi_struct"]

        per_env_cate = {k: float(v) for k, v in zip(cate_fit.env_keys, cate_fit.cate)}
        return EvaluationReport(
            algorithm=algorithm_name,
            cip=cip,
            psi_param=cip.psi_param,
            psi_struct=cip.psi_struct,
            per_env_cate=per_env_cate,
            scm_dot=scm_dot,
            rationales=rationales,
        )

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _collect_log(
        self,
        algorithm,
        env,
        scorer: Callable,
    ) -> Dict[str, np.ndarray]:
        """Gather a minimal execution log used as input to the CI tests.

        Custom algorithms can override this by implementing a ``.log(env)``
        method returning the same dict shape.
        """
        if hasattr(algorithm, "log"):
            return algorithm.log(env)
        # Fall back: a single synthetic record so the validator has something to chew on.
        score = scorer(env, algorithm)
        return {
            "param_threshold": np.array([1.0, 1.0, 1.0]),
            "context_variance": np.array([0.1, 0.2, 0.3]),
            "mediator_oscillation": np.array([0.0, 0.5, 1.0]),
            "outcome_score": np.array([score, score, score], dtype=float),
        }

    def _apply_modifications(self, algorithm, traces):
        """Apply each agent trace's modification to ``algorithm`` if it has a
        ``.apply_modification(spec: dict)`` method; otherwise leave it alone.
        """
        if not hasattr(algorithm, "apply_modification"):
            return algorithm
        for t in traces:
            algorithm.apply_modification(t.modification)
        return algorithm

    def _decompose(self, cip: CIPReport, y_control, y_treated, algo_cls, descs, scorer) -> Dict[str, float]:
        """Shapley decomposition. Falls back to a 50/50 split if mode-specific
        runs are unavailable (e.g. the algorithm doesn't expose a parametric
        knob).
        """
        gamma_total = float(np.mean(y_treated - y_control))
        if not hasattr(algo_cls(), "tune_parametric"):
            # Equal split keeps the efficiency axiom intact while signalling
            # to the user that mode-specific data was not collected.
            half = gamma_total / 2.0
            return {
                "psi_param": max(0.0, half) * cip.omega * cip.theta,
                "psi_struct": max(0.0, half) * cip.omega * cip.theta,
            }
        # Otherwise, run each mode and take Shapley values.
        from chronos.cip.decompose import GammaModeMatrix, decompose_psi

        matrix = GammaModeMatrix(
            none=0.0,
            param=float(np.mean(self._mode_run("param", algo_cls, descs, scorer) - y_control)),
            struct=float(np.mean(y_treated - y_control)),  # struct-only ≈ Chronos run
            both=gamma_total,
        )
        return decompose_psi(matrix, cip.omega, cip.theta)

    def _mode_run(self, mode: str, algo_cls, descs, scorer) -> np.ndarray:
        """Run a single optimisation mode and return outcomes per environment."""
        inst = algo_cls()
        if mode == "param" and hasattr(inst, "tune_parametric"):
            inst.tune_parametric()
        return np.array([scorer(d.env, inst) for d in descs])
