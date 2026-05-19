"""Reproduce the CartPole results in §Results.

Usage:

    python experiments/run_cartpole.py --algorithms pid lqr bang_bang --seeds 5

Outputs a JSON results file under ``results/cartpole/<timestamp>/``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List

# Make the repo importable when run as ``python experiments/run_cartpole.py``.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

import algorithms.cartpole  # noqa: F401 — register algorithms
from baselines.crucible import Crucible
from chronos.agent.policy_causal import PolicyCausalAgent, PolicyCausalConfig
from chronos.utils.registry import get_algorithm
from chronos.utils.seeding import set_global_seed


def _make_env(seed: int = 0):
    import gymnasium as gym

    return gym.make("CartPole-v1")


def _evaluate(algo, n_episodes: int = 10, seed: int = 0) -> float:
    """Average reward over ``n_episodes`` episodes."""
    env = _make_env()
    rewards = []
    for ep in range(n_episodes):
        rewards.append(algo.evaluate(env, seed=seed + ep))
    env.close()
    return float(np.mean(rewards))


def run(args) -> dict:
    out: dict = {"algorithms": {}, "config": vars(args)}
    for algo_name in args.algorithms:
        algo_cls = get_algorithm(algo_name)
        baseline_means: List[float] = []
        crucible_means: List[float] = []
        chronos_means: List[float] = []

        for seed in range(args.seeds):
            set_global_seed(seed)

            # Baseline: untouched algorithm.
            baseline_means.append(_evaluate(algo_cls(), n_episodes=args.episodes, seed=seed))

            # Crucible: LLM + Bayesian tuning, no causal validation.
            crucible = Crucible()
            tuned = crucible.optimise(algo_cls, scorer=_evaluate, env=_make_env(), algo_name=algo_name)
            crucible_means.append(_evaluate(tuned, n_episodes=args.episodes, seed=seed))

            # Chronos: full pipeline.
            cfg = PolicyCausalConfig(max_iterations=2)
            agent = PolicyCausalAgent(config=cfg)
            inst = algo_cls()
            log = inst.log(_make_env())
            traces = agent.run(algo_name=algo_name, domain="CartPole",
                               execution_log=log, env_hint="CartPole-v1")
            for t in traces:
                if hasattr(inst, "apply_modification"):
                    inst.apply_modification(t.modification)
            inst.tune_parametric()
            chronos_means.append(_evaluate(inst, n_episodes=args.episodes, seed=seed))

        out["algorithms"][algo_name] = {
            "baseline_mean": float(np.mean(baseline_means)),
            "baseline_std":  float(np.std(baseline_means)),
            "crucible_mean": float(np.mean(crucible_means)),
            "crucible_std":  float(np.std(crucible_means)),
            "chronos_mean":  float(np.mean(chronos_means)),
            "chronos_std":   float(np.std(chronos_means)),
        }
        print(
            f"{algo_name:>10s}  "
            f"base={out['algorithms'][algo_name]['baseline_mean']:6.1f}  "
            f"crucible={out['algorithms'][algo_name]['crucible_mean']:6.1f}  "
            f"chronos={out['algorithms'][algo_name]['chronos_mean']:6.1f}"
        )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--algorithms", nargs="+", default=["bang_bang", "pid", "lqr"])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--output-dir", default="results/cartpole")
    args = p.parse_args()

    results = run(args)

    out_dir = Path(args.output_dir) / time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\nResults written to {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
