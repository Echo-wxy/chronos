"""Smoke tests for the Chronos reference implementation.

Run with:

    pytest tests/ -v

These tests do **not** exercise the heavy optional dependencies
(``sentence-transformers``, ``torch_geometric``) — they only verify that the
public API behaves as documented and that every module imports cleanly.
"""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import sys
from pathlib import Path

import numpy as np
import pytest

# Allow running the tests without ``pip install -e .``.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ---------------------------------------------------------------------- #
# 1. Top-level imports                                                   #
# ---------------------------------------------------------------------- #
def test_top_level_imports() -> None:
    from chronos import Chronos, register_algorithm, get_algorithm, __version__
    assert callable(register_algorithm)
    assert callable(get_algorithm)
    assert Chronos.__name__ == "Chronos"
    assert isinstance(__version__, str) and __version__


def test_submodule_imports() -> None:
    import chronos.agent.llm                  # noqa: F401
    import chronos.agent.policy_causal        # noqa: F401
    import chronos.agent.scm                  # noqa: F401
    import chronos.agent.pc_algorithm         # noqa: F401
    import chronos.agent.ci_tests             # noqa: F401
    import chronos.cip.score                  # noqa: F401
    import chronos.cip.efficacy               # noqa: F401
    import chronos.cip.robustness             # noqa: F401
    import chronos.cip.decompose              # noqa: F401
    import chronos.environment.semantic       # noqa: F401
    import chronos.environment.structural     # noqa: F401
    import chronos.environment.behavioral     # noqa: F401
    import chronos.environment.fused          # noqa: F401
    import chronos.framework                  # noqa: F401


def test_algorithm_packages_register() -> None:
    import algorithms.cartpole  # noqa: F401
    import algorithms.abr       # noqa: F401
    import algorithms.scheduling  # noqa: F401
    from chronos.utils.registry import _REGISTRY
    # A handful of names should be present after importing the algorithm packages.
    for name in ("bang_bang", "pid", "lqr", "bba", "mpc", "hyb", "sjf"):
        assert name in _REGISTRY, f"Algorithm {name!r} should have been registered"


# ---------------------------------------------------------------------- #
# 2. SCM round-trip                                                      #
# ---------------------------------------------------------------------- #
def test_scm_from_dict_to_dot_roundtrip() -> None:
    from chronos.agent.scm import SCM

    spec = {
        "nodes": [
            {"name": "a", "group": "X", "description": "param"},
            {"name": "b", "group": "C", "description": "context"},
            {"name": "c", "group": "Y", "description": "outcome"},
        ],
        "edges": [
            {"src": "a", "dst": "b"},
            {"src": "b", "dst": "c"},
        ],
    }
    scm = SCM.from_dict(spec)
    assert len(scm.nodes) == 3
    assert len(scm.edges) == 2
    assert scm.is_acyclic()
    dot = scm.to_dot()
    assert "digraph" in dot
    assert '"a"' in dot and '"b"' in dot and '"c"' in dot


def test_scm_detects_cycles() -> None:
    from chronos.agent.scm import SCM

    spec = {
        "nodes": [
            {"name": "a", "group": "X", "description": ""},
            {"name": "b", "group": "C", "description": ""},
        ],
        "edges": [{"src": "a", "dst": "b"}, {"src": "b", "dst": "a"}],
    }
    scm = SCM.from_dict(spec)
    assert not scm.is_acyclic()


# ---------------------------------------------------------------------- #
# 3. CI tests                                                            #
# ---------------------------------------------------------------------- #
def test_fisher_z_rejects_strong_dependence() -> None:
    from chronos.agent.ci_tests import fisher_z_test

    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    y = 2.0 * x + 0.1 * rng.normal(size=200)
    result = fisher_z_test(x, y)
    assert result["p_value"] < 0.01
    assert result["independent"] is False


def test_fisher_z_accepts_independence() -> None:
    from chronos.agent.ci_tests import fisher_z_test

    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    y = rng.normal(size=200)
    result = fisher_z_test(x, y)
    assert result["p_value"] > 0.01
    assert result["independent"] is True


def test_ci_test_dispatch_handles_constants() -> None:
    from chronos.agent.ci_tests import ci_test

    x = np.ones(20)
    y = np.arange(20, dtype=float)
    # Constant input should be treated as independent rather than crashing.
    result = ci_test(x, y)
    assert result["independent"] is True


# ---------------------------------------------------------------------- #
# 4. Policy-Causal Agent (MockLLM)                                       #
# ---------------------------------------------------------------------- #
def test_policy_causal_agent_runs_end_to_end() -> None:
    from chronos.agent.llm import MockLLM
    from chronos.agent.policy_causal import PolicyCausalAgent, PolicyCausalConfig

    rng = np.random.default_rng(0)
    log = {
        "param_threshold":     rng.normal(size=50),
        "context_variance":    rng.normal(size=50),
        "mediator_oscillation": rng.normal(size=50),
        "outcome_score":       rng.normal(size=50),
    }
    cfg = PolicyCausalConfig(max_iterations=1, ensemble_size=1)
    agent = PolicyCausalAgent(llm=MockLLM(), config=cfg)
    traces = agent.run(
        algo_name="bang_bang", domain="cartpole",
        execution_log=log, env_hint="CartPole-v1",
    )
    assert len(traces) == 1
    t = traces[0]
    assert t.scm is not None
    assert isinstance(t.modification, dict)
    assert "modification" in t.modification


def test_mock_llm_is_domain_aware() -> None:
    """The MockLLM should return ABR-flavoured SCMs when ``domain="abr"``."""
    from chronos.agent.llm import MockLLM
    import json

    llm = MockLLM()
    abr_prompt = "Algorithm: hyb\nDomain: abr\nStructural Causal Model"
    cart_prompt = "Algorithm: bang_bang\nDomain: cartpole\nStructural Causal Model"

    abr_spec = json.loads(llm.complete(abr_prompt))
    cart_spec = json.loads(llm.complete(cart_prompt))

    abr_names  = {n["name"] for n in abr_spec["nodes"]}
    cart_names = {n["name"] for n in cart_spec["nodes"]}
    assert "qoe" in abr_names
    assert "outcome_score" in cart_names
    assert abr_names != cart_names


# ---------------------------------------------------------------------- #
# 5. CIP score                                                           #
# ---------------------------------------------------------------------- #
def test_composite_cip_is_nonneg() -> None:
    from chronos.cip.efficacy import CATEFit
    from chronos.cip.score import composite_cip

    cate_fit = CATEFit(
        env_keys=["a", "b"],
        cate=np.array([0.3, 0.5]),
    )
    cip = composite_cip(cate_fit, np.ones(2), lam=1.0)
    assert cip.psi >= 0.0
    assert cip.gamma > 0.0
    assert 0.0 < cip.omega <= 1.0
    assert 0.0 < cip.theta <= 1.0


def test_shapley_decomposition_satisfies_efficiency() -> None:
    """Ψ_param + Ψ_struct should reconstruct Ψ within numerical noise."""
    from chronos.cip.decompose import GammaModeMatrix, decompose_psi

    matrix = GammaModeMatrix(none=0.0, param=0.3, struct=0.5, both=1.0)
    out = decompose_psi(matrix, omega=0.8, theta=0.7)
    total = out["psi_param"] + out["psi_struct"]
    expected = matrix.both * 0.8 * 0.7
    assert abs(total - expected) < 1e-9


# ---------------------------------------------------------------------- #
# 6. CartPole end-to-end smoke test                                      #
# ---------------------------------------------------------------------- #
def test_cartpole_bangbang_improves_with_modification() -> None:
    pytest.importorskip("gymnasium")
    import gymnasium as gym
    import algorithms.cartpole  # noqa: F401
    from chronos.utils.registry import get_algorithm

    def rollout(controller, seed: int = 0) -> float:
        env = gym.make("CartPole-v1")
        obs, _ = env.reset(seed=seed)
        total = 0.0
        for _ in range(500):
            a = controller.act(obs)
            obs, r, term, trunc, _ = env.step(a)
            total += r
            if term or trunc:
                break
        return total

    cls = get_algorithm("bang_bang")
    base = rollout(cls(), seed=0)

    tuned = cls()
    tuned.apply_modification({"modification": "k1*x + k2*x_dot", "target_param": "use_pd"})
    after = rollout(tuned, seed=0)

    # The paper's case study: PD modification dramatically improves reward.
    assert after > base + 50, f"Expected improvement, got base={base}, after={after}"
