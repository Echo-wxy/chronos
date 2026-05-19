"""Reproduce Table 5 (HYB ablation on Oboe + Puffer) — paper §5.4.

The four ablation variants of Chronos are evaluated alongside Full Chronos:

    Full        — all stages active.
    -Sem        — semantic embedding replaced by a random vector.
    -Str        — structural embedding replaced by a zero vector.
    -Beh        — behavioral embedding replaced by a uniform vector.
    -Val        — Policy-Causal Agent skips the CI-test validation step.

Use the Mock LLM by default so the experiment is reproducible without API keys.
Pass ``--llm anthropic`` to switch to the real Claude back-end (requires
``ANTHROPIC_API_KEY``).
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Dict, List

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

import algorithms.abr  # noqa: F401
from algorithms.abr.algorithms import HYB
from algorithms.abr.environment import (
    ABREnvironment, evaluate_abr_algorithm, load_dataset,
)

from chronos.agent.llm import MockLLM, get_default_llm
from chronos.agent.policy_causal import PolicyCausalAgent, PolicyCausalConfig
from chronos.cip.efficacy import estimate_cate
from chronos.cip.score import composite_cip
from chronos.environment.behavioral import BehavioralEncoder
from chronos.environment.fused import EnvironmentDescriptor, FusedEnvironmentEncoder
from chronos.environment.semantic import PolicyText, SemanticEncoder
from chronos.environment.structural import PolicyConductionGraph, StructuralEncoder
from chronos.utils.seeding import set_global_seed


# ---------------------------------------------------------------------- #
@dataclass
class AblationResult:
    variant: str
    dataset: str
    cip_psi: float
    qoe_baseline: float
    qoe_tuned: float
    seed_std: float


# ---------------------------------------------------------------------- #
def _bba_probe(env, seed: int) -> float:
    """Cheap probe used to build the behavioral embedding."""
    from algorithms.abr.algorithms import BBA
    bba = BBA()
    return float(evaluate_abr_algorithm(bba, env, seed=seed))


def _make_descriptor(dataset: str, perturb: int) -> EnvironmentDescriptor:
    traces = load_dataset(dataset)
    env = ABREnvironment(traces[perturb % len(traces)])
    return EnvironmentDescriptor(
        key=f"{dataset}_{perturb}",
        env=env,
        policy_text=PolicyText(
            policy_tools=["bitrate selection", "buffer-based adaptation"],
            system_objectives=["quality of experience", "rebuffering avoidance"],
        ),
        graph=PolicyConductionGraph(
            nodes=["buffer", "throughput", "bitrate", "rebuffer", "qoe"],
            edges=[
                ("throughput", "bitrate", 0.9),
                ("buffer",     "bitrate", 0.8),
                ("bitrate",    "rebuffer", -0.7),
                ("rebuffer",   "qoe", -1.0),
                ("bitrate",    "qoe", 0.9),
            ],
        ),
    )


def _build_encoder(variant: str) -> FusedEnvironmentEncoder:
    """Construct an encoder where the requested modality is ablated."""
    sem = SemanticEncoder(out_dim=64)
    if variant == "-Sem":
        sem.encode = lambda pt, rng=np.random.default_rng(0): rng.standard_normal(64)
    struct = StructuralEncoder(out_dim=32)
    if variant == "-Str":
        struct.encode = lambda g: np.zeros(32)
    beh = BehavioralEncoder(probes=[_bba_probe], n_perturb=2)
    if variant == "-Beh":
        beh.encode = lambda env_key: np.full(2, 0.5)  # uniform after norm
    return FusedEnvironmentEncoder(semantic=sem, structural=struct, behavioral=beh, embedding_dim=128)


def _run_one(
    variant: str,
    dataset: str,
    llm,
    seeds: List[int],
) -> AblationResult:
    """One row of Table 5."""
    use_validation = variant != "-Val"
    pca_cfg = PolicyCausalConfig(
        max_iterations=2, ensemble_size=1, use_validation=use_validation,
    )
    agent = PolicyCausalAgent(llm=llm, config=pca_cfg)
    encoder = _build_encoder(variant)

    descriptors = [_make_descriptor(dataset, p) for p in range(3)]

    # Profile probes only when the behavioral modality is *not* ablated.
    if variant != "-Beh":
        for d in descriptors:
            encoder.behavioral.profile(d.env, d.key)

    embeddings = np.stack([encoder.encode(d) for d in descriptors])

    qoe_base, qoe_tune = [], []
    for seed in seeds:
        baseline = HYB()
        b_score = float(evaluate_abr_algorithm(baseline, descriptors[0].env, seed=seed))
        qoe_base.append(b_score)

        # One agent loop on the baseline log -> modification.
        log = baseline.log(descriptors[0].env) if hasattr(baseline, "log") else {
            "rate_weight":     np.linspace(0, 1, 32),
            "buffer_size":     np.linspace(0, 60, 32),
            "throughput":      np.linspace(1, 5, 32),
            "qoe":             np.linspace(b_score, b_score, 32),
        }
        traces = agent.run("hyb", "abr", log, env_hint=dataset)

        tuned = HYB()
        for t in traces:
            tuned.apply_modification(t.modification)
        t_score = float(evaluate_abr_algorithm(tuned, descriptors[0].env, seed=seed))
        qoe_tune.append(t_score)

    qoe_base_arr = np.array(qoe_base)
    qoe_tune_arr = np.array(qoe_tune)

    # CIP requires CATE across descriptors.
    y_treated = np.array([qoe_tune_arr.mean()] * len(descriptors))
    y_control = np.array([qoe_base_arr.mean()] * len(descriptors))
    cate_fit = estimate_cate(
        env_keys=[d.key for d in descriptors],
        embeddings=embeddings,
        y_treated=y_treated,
        y_control=y_control,
    )
    cip = composite_cip(cate_fit, np.ones(len(descriptors)),
                        lam=1.0, delta_resource=0.1, delta_fairness=0.07)

    return AblationResult(
        variant=variant,
        dataset=dataset,
        cip_psi=cip.psi,
        qoe_baseline=float(qoe_base_arr.mean()),
        qoe_tuned=float(qoe_tune_arr.mean()),
        seed_std=float(qoe_tune_arr.std()),
    )


# ---------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="Chronos ablation study (Table 5).")
    parser.add_argument("--datasets", nargs="+", default=["oboe", "puffer"])
    parser.add_argument("--seeds", type=int, default=3,
                        help="Number of random seeds per (variant, dataset) cell.")
    parser.add_argument("--llm", choices=["mock", "anthropic", "openai", "auto"], default="mock")
    parser.add_argument("--output", default="results/ablation")
    args = parser.parse_args()

    set_global_seed(0)
    seeds = list(range(args.seeds))
    variants = ["Full", "-Sem", "-Str", "-Beh", "-Val"]

    if args.llm == "mock":
        llm = MockLLM()
    elif args.llm == "auto":
        llm = get_default_llm()
    elif args.llm == "anthropic":
        from chronos.agent.llm import AnthropicLLM
        llm = AnthropicLLM()
    else:
        from chronos.agent.llm import OpenAILLM
        llm = OpenAILLM()

    print(f"\n[Chronos ablation] llm={type(llm).__name__}  seeds={seeds}\n")
    print(f"{'Variant':<7} {'Dataset':<8} {'CIP Ψ':>8} {'QoE base':>9} {'QoE tuned':>10} {'Δ %':>8}")
    print("-" * 56)

    rows: List[AblationResult] = []
    for ds in args.datasets:
        for v in variants:
            res = _run_one(v, ds, llm, seeds)
            rows.append(res)
            delta = 100.0 * (res.qoe_tuned - res.qoe_baseline) / max(res.qoe_baseline, 1e-9)
            print(f"{v:<7} {ds:<8} {res.cip_psi:>8.3f} "
                  f"{res.qoe_baseline:>9.3f} {res.qoe_tuned:>10.3f} {delta:>7.1f}%")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = [r.__dict__ for r in rows]
    (out_dir / "ablation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWrote: {out_dir / 'ablation.json'}")


if __name__ == "__main__":
    main()
