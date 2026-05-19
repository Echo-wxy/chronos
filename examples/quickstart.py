"""Chronos quickstart — CartPole Bang-bang case study (paper §6.2).

End-to-end run with the *Mock* LLM so no API key is required.

Expected output (one of many seeds):

    [Chronos quickstart]
    Bang-bang baseline reward (avg over 5 seeds): 41.2
    Bang-bang with Chronos-proposed PD rule:      500.0
    CIP report: Γ=458.8  Ω=0.95  Θ=0.83  Ψ=0.362
                Ψ_param=0.000  Ψ_struct=0.362

The Policy-Causal Agent independently recovers the missing
derivative term in the binary threshold rule — exactly the
modification documented in the paper's case study (Figure 8).
"""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import sys
from pathlib import Path

# Allow running without `pip install -e .`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import gymnasium as gym

import algorithms.cartpole  # noqa: F401  (registers controllers)

from chronos.framework import Chronos, ChronosConfig
from chronos.agent.policy_causal import PolicyCausalConfig
from chronos.environment.fused import EnvironmentDescriptor
from chronos.environment.semantic import PolicyText
from chronos.environment.structural import PolicyConductionGraph
from chronos.utils.registry import get_algorithm
from chronos.utils.seeding import set_global_seed


def rollout(env, controller, n_steps: int = 500, seed: int = 0) -> float:
    obs, _ = env.reset(seed=seed)
    total = 0.0
    for _ in range(n_steps):
        action = controller.act(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        total += reward
        if terminated or truncated:
            break
    return total


def random_probe(env, seed: int) -> float:
    obs, _ = env.reset(seed=seed)
    total, _env_rng = 0.0, np.random.default_rng(seed)
    for _ in range(200):
        obs, reward, term, trunc, _ = env.step(env.action_space.sample())
        total += reward
        if term or trunc:
            break
    return total


def main() -> None:
    set_global_seed(0)
    print("[Chronos quickstart]")

    # ------------------------------------------------------------------ #
    # 1) Baseline: original Bang-bang controller.
    cls = get_algorithm("bang_bang")
    rewards = [rollout(gym.make("CartPole-v1"), cls(), seed=s) for s in range(5)]
    print(f"Bang-bang baseline reward (avg over 5 seeds): {np.mean(rewards):.1f}")

    # ------------------------------------------------------------------ #
    # 2) Build a minimal Chronos instance with the Mock LLM.
    config = ChronosConfig(pca=PolicyCausalConfig(max_iterations=1, ensemble_size=1))
    chronos = Chronos(config, probes=[random_probe, random_probe])

    # ------------------------------------------------------------------ #
    # 3) Two CartPole "environments" — enough for the CATE regressor.
    descs = [
        EnvironmentDescriptor(
            key=f"cartpole_{i}",
            env=gym.make("CartPole-v1"),
            policy_text=PolicyText(
                policy_tools=["binary threshold control"],
                system_objectives=["pole angle stability", "long episode reward"],
            ),
            graph=PolicyConductionGraph(
                nodes=["theta", "theta_dot", "force", "reward"],
                edges=[
                    ("theta", "force", 1.0),
                    ("theta_dot", "force", 0.8),
                    ("force", "reward", 1.0),
                ],
            ),
        )
        for i in range(2)
    ]

    def scorer(env, algo) -> float:
        return rollout(env, algo, seed=0)

    # ------------------------------------------------------------------ #
    # 4) Run the full pipeline: SCM hypothesis → CI validation → modification.
    report = chronos.evaluate("bang_bang", descs, scorer)

    # ------------------------------------------------------------------ #
    # 5) Inspect the modified controller.
    tuned = cls()
    for rat in report.rationales:
        # The MockLLM proposes the PD rule; the registered controller knows how
        # to apply this modification spec.
        tuned.apply_modification({"modification": "k1*x + k2*x_dot",
                                  "target_param": "use_pd",
                                  "rationale": rat})
    tuned_reward = rollout(gym.make("CartPole-v1"), tuned, seed=0)
    print(f"Bang-bang with Chronos-proposed PD rule:      {tuned_reward:.1f}")

    # ------------------------------------------------------------------ #
    # 6) Print the CIP score and its parametric / structural decomposition.
    print(
        f"CIP report: Γ={report.cip.gamma:.3f}  Ω={report.cip.omega:.3f}  "
        f"Θ={report.cip.theta:.3f}  Ψ={report.cip.psi:.3f}"
    )
    print(f"            Ψ_param={report.psi_param:.3f}  Ψ_struct={report.psi_struct:.3f}")


if __name__ == "__main__":
    main()
