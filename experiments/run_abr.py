"""Reproduce the ABR results in §Results and Figure dataset_improvement.

Usage:

    python experiments/run_abr.py --algorithm hyb --datasets oboe fcc 3g puffer --seeds 5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

import algorithms.abr  # noqa: F401 — register algorithms
from algorithms.abr.environment import ABREnvironment, evaluate_abr_algorithm, load_dataset
from baselines.crucible import Crucible
from chronos.agent.policy_causal import PolicyCausalAgent, PolicyCausalConfig
from chronos.utils.registry import get_algorithm
from chronos.utils.seeding import set_global_seed


def _evaluate(algorithm, traces, seed: int = 0) -> float:
    scores = [evaluate_abr_algorithm(algorithm, ABREnvironment(t), seed=seed) for t in traces]
    return float(np.mean(scores))


def run(args) -> dict:
    out: dict = {"datasets": {}, "config": vars(args)}
    for ds_name in args.datasets:
        traces = load_dataset(ds_name)
        baseline_means: list = []
        crucible_means: list = []
        chronos_means: list = []

        for seed in range(args.seeds):
            set_global_seed(seed)
            algo_cls = get_algorithm(args.algorithm)

            # Baseline.
            baseline_means.append(_evaluate(algo_cls(), traces, seed))

            # Crucible.
            crucible = Crucible()
            tuned = crucible.optimise(algo_cls, scorer=_evaluate, env=traces, algo_name=args.algorithm)
            crucible_means.append(_evaluate(tuned, traces, seed))

            # Chronos.
            agent = PolicyCausalAgent(config=PolicyCausalConfig(max_iterations=3))
            inst = algo_cls()
            log = inst.log(ABREnvironment(traces[0]))
            ag_traces = agent.run(
                algo_name=args.algorithm,
                domain="ABR",
                execution_log=log,
                env_hint=f"dataset={ds_name}",
            )
            for t in ag_traces:
                inst.apply_modification(t.modification)
            inst.tune_parametric()
            chronos_means.append(_evaluate(inst, traces, seed))

        rel_crucible = (np.mean(crucible_means) - np.mean(baseline_means)) / max(1e-9, abs(np.mean(baseline_means)))
        rel_chronos = (np.mean(chronos_means) - np.mean(baseline_means)) / max(1e-9, abs(np.mean(baseline_means)))
        out["datasets"][ds_name] = {
            "baseline":           [float(np.mean(baseline_means)), float(np.std(baseline_means))],
            "crucible":           [float(np.mean(crucible_means)), float(np.std(crucible_means))],
            "chronos":            [float(np.mean(chronos_means)),  float(np.std(chronos_means))],
            "rel_improvement_crucible_pct": float(100 * rel_crucible),
            "rel_improvement_chronos_pct":  float(100 * rel_chronos),
        }
        print(f"{ds_name:>8s}  base={np.mean(baseline_means):.3f}  "
              f"crucible={np.mean(crucible_means):.3f} (+{100*rel_crucible:.1f}%)  "
              f"chronos={np.mean(chronos_means):.3f} (+{100*rel_chronos:.1f}%)")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--algorithm", default="hyb",
                   choices=["bba", "mpc", "hyb", "bola", "pitree"])
    p.add_argument("--datasets", nargs="+", default=["oboe", "fcc", "3g", "puffer"])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--output-dir", default="results/abr")
    args = p.parse_args()

    results = run(args)

    out_dir = Path(args.output_dir) / time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\nResults written to {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
