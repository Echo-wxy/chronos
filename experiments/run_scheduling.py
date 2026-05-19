"""Reproduce the scheduling results in §Results and Table ablation_scheduling.

Usage:

    python experiments/run_scheduling.py --algorithm sjf --seeds 5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

import algorithms.scheduling  # noqa: F401 — register algorithms
from algorithms.scheduling.scheduler import SchedulingEnvironment, run_scheduler
from baselines.crucible import Crucible
from chronos.agent.policy_causal import PolicyCausalAgent, PolicyCausalConfig
from chronos.utils.registry import get_algorithm
from chronos.utils.seeding import set_global_seed


def _evaluate(algo, seed: int = 0) -> float:
    env = SchedulingEnvironment(seed=seed)
    return run_scheduler(algo, env=env, seed=seed)


def run(args) -> dict:
    baseline: list = []
    crucible_scores: list = []
    chronos_scores: list = []

    algo_cls = get_algorithm(args.algorithm)
    for seed in range(args.seeds):
        set_global_seed(seed)

        baseline.append(_evaluate(algo_cls(), seed))

        crucible = Crucible()
        tuned = crucible.optimise(algo_cls, scorer=_evaluate, env=None, algo_name=args.algorithm)
        crucible_scores.append(_evaluate(tuned, seed))

        agent = PolicyCausalAgent(config=PolicyCausalConfig(max_iterations=2))
        inst = algo_cls()
        log = inst.log(SchedulingEnvironment(seed=seed))
        ag_traces = agent.run(
            algo_name=args.algorithm,
            domain="Scheduling",
            execution_log=log,
            env_hint=f"TPC-H seed={seed}",
        )
        for t in ag_traces:
            inst.apply_modification(t.modification)
        chronos_scores.append(_evaluate(inst, seed))

    result = {
        "algorithm": args.algorithm,
        "baseline_avg_fct":  [float(np.mean(baseline)),       float(np.std(baseline))],
        "crucible_avg_fct":  [float(np.mean(crucible_scores)), float(np.std(crucible_scores))],
        "chronos_avg_fct":   [float(np.mean(chronos_scores)),  float(np.std(chronos_scores))],
        "config": vars(args),
    }
    print(f"{args.algorithm:>10s}  "
          f"base={np.mean(baseline):.1f}  "
          f"crucible={np.mean(crucible_scores):.1f}  "
          f"chronos={np.mean(chronos_scores):.1f}")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--algorithm", default="sjf", choices=["sjf", "fifo", "mf", "tetris"])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--output-dir", default="results/scheduling")
    args = p.parse_args()

    results = run(args)

    out_dir = Path(args.output_dir) / time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\nResults written to {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
