# Chronos

**A Causal Inference Framework for Quantifying and Guiding Control Algorithm
Improvement in Complex Computing Systems**

This repository contains the reference implementation of the **Chronos** framework
introduced in the paper:

> *Chronos: A Causal Inference Framework for Quantifying and Guiding Control
> Algorithm Improvement in Complex Computing Systems.* Submitted to PeerJ
> Computer Science.

Chronos integrates three components:

1. **Augmented Environment Causal Representation** — a multimodal embedding
   fusing semantic signals (policy text), structural signals (a Policy
   Conduction Graph), and behavioral signals (probe algorithm profiling).
2. **Policy-Causal Agent** — an LLM-driven loop that proposes algorithm
   modifications, validates each one with a Structural Causal Model (SCM) and
   conditional independence tests, and emits code edits.
3. **Causal Improvement Potential (CIP)** — a composite score
   `Ψ = Γ · Ω · Θ` (efficacy × robustness × cost adjustment), decomposable into
   parametric and structural sub-scores via Shapley values.

The reference implementation is deliberately **lightweight and self-contained**:
it runs on a laptop without GPUs, uses small synthetic traces by default,
and exposes hooks for plugging in real LLMs (Anthropic, OpenAI) and full
network/scheduling datasets.

---

## Repository layout

```
chronos/
├── chronos/                  # Core framework
│   ├── environment/          # Augmented environment representation
│   │   ├── semantic.py       #   - policy-text semantic embedding (E_s)
│   │   ├── structural.py     #   - Policy Conduction Graph + GAT-style aggregator (E_g)
│   │   ├── behavioral.py     #   - probe-algorithm profiling (E_p)
│   │   └── fused.py          #   - fused embedding V*(E_k) + affinity
│   ├── agent/                # Policy-Causal Agent
│   │   ├── scm.py            #   - SCM data structure
│   │   ├── ci_tests.py       #   - Fisher-z and G^2 conditional independence tests
│   │   ├── pc_algorithm.py   #   - simplified PC algorithm
│   │   ├── llm.py            #   - LLM interface (mock + real)
│   │   └── policy_causal.py  #   - hypothesis → validation → modification loop
│   ├── cip/                  # Causal Improvement Potential
│   │   ├── efficacy.py       #   - Γ : CATE-weighted affinity
│   │   ├── robustness.py     #   - Ω : variance-discounted robustness + Θ cost adjustment
│   │   ├── score.py          #   - composite Ψ
│   │   └── decompose.py      #   - Ψ_param / Ψ_struct via Shapley
│   └── utils/                # Misc utilities (seeding, logging, registry)
├── algorithms/               # Reference control algorithms
│   ├── cartpole/             #   PID, LQR, Bang-bang, DQN
│   ├── abr/                  #   BBA, MPC, HYB, BOLA, Pitree
│   └── scheduling/           #   SJF, FIFO, MF, Tetris
├── baselines/
│   └── crucible.py           # LLM-only baseline (Crucible)
├── experiments/              # Reproduce paper results
│   ├── run_cartpole.py
│   ├── run_abr.py
│   ├── run_scheduling.py
│   └── run_ablation.py
├── examples/
│   └── quickstart.py         # 30-line end-to-end demo
├── configs/                  # YAML configs for all experiments
├── tests/                    # Unit tests (pytest)
├── docs/                     # Additional documentation
├── requirements.txt
├── setup.py
└── LICENSE
```

---

## Installation

```bash
git clone https://github.com/<your-username>/chronos.git
cd chronos
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

Python 3.9+ is required. All dependencies are CPU-only.

To use a real LLM for hypothesis generation, set one of:

```bash
export ANTHROPIC_API_KEY=...   # Claude (recommended; matches the paper)
export OPENAI_API_KEY=...      # OpenAI GPT
```

Without an API key, Chronos falls back to a deterministic mock LLM that
produces template-based hypotheses — sufficient for verifying the pipeline
end-to-end on CartPole.

---

## Quick start

A 30-second demo on CartPole-v1:

```bash
python examples/quickstart.py
```

Expected output (5 seeds, MockLLM, no API key needed):

```
[Chronos quickstart]
Bang-bang baseline reward (avg over 5 seeds): 37.6
Bang-bang with Chronos-proposed PD rule:      334.0
CIP report: Γ=293.000  Ω=1.000  Θ=1.000  Ψ=293.000
            Ψ_param=0.000  Ψ_struct=293.000
```

The Policy-Causal Agent recovers — independently and from execution traces alone — that the binary threshold rule lacks a derivative term. This reproduces the CartPole case study from §6.2 of the paper.

You can also drive every experiment through the bundled CLI:

```bash
chronos quickstart                              # CartPole demo
chronos cartpole --algorithms bang_bang pid     # full CartPole table
chronos abr      --datasets oboe puffer         # ABR experiments
chronos schedule --algorithm sjf                # Spark scheduling
chronos ablation --datasets oboe puffer         # Table 5
chronos test                                    # run pytest suite
```

---

## Reproducing paper results

Each experiment writes results to `./results/<experiment>/<timestamp>/`.

```bash
# CartPole: PID, LQR, Bang-bang lifted to ceiling
python experiments/run_cartpole.py --algorithms pid lqr bang_bang --seeds 5

# ABR: HYB on Oboe, FCC, 3G, Puffer
python experiments/run_abr.py --algorithm hyb --datasets oboe fcc 3g puffer --seeds 5

# Scheduling: SJF on Spark TPC-H
python experiments/run_scheduling.py --algorithm sjf --seeds 5

# Ablations (Table 5: -Sem, -Str, -Beh, -Val)
python experiments/run_ablation.py --datasets oboe puffer --seeds 5
```

By default every experiment uses the deterministic `MockLLM` so results
reproduce exactly across machines. Set `ANTHROPIC_API_KEY` (or pass
`--llm anthropic` to `run_ablation.py`) to switch to the real Claude
back-end used in the paper.

---

## Plugging in your own algorithm

```python
import gymnasium as gym
from chronos import Chronos, register_algorithm
from chronos.framework import ChronosConfig
from chronos.environment.fused import EnvironmentDescriptor
from chronos.environment.semantic import PolicyText
from chronos.environment.structural import PolicyConductionGraph

@register_algorithm("my_controller")
class MyController:
    threshold: float = 0.0

    def act(self, state):                          # required
        return 1 if state[2] > self.threshold else 0

    def apply_modification(self, spec: dict):      # required for the agent
        if "derivative" in spec.get("modification", "").lower():
            self.threshold = 0.0                   # apply your edit

    def tune_parametric(self):                     # optional (used by Ψ_param/Ψ_struct)
        pass


def probe(env, seed):                              # for the behavioral encoder
    obs, _ = env.reset(seed=seed)
    return sum(env.step(env.action_space.sample())[1] for _ in range(100))


framework = Chronos.from_config("configs/cartpole_default.yaml", probes=[probe])

descriptors = [EnvironmentDescriptor(
    key=f"env_{i}", env=gym.make("CartPole-v1"),
    policy_text=PolicyText(["threshold"], ["stability"]),
    graph=PolicyConductionGraph(["theta", "force"], [("theta", "force", 1.0)]),
) for i in range(2)]


def scorer(env, algo):                             # outcome metric
    obs, _ = env.reset(seed=0); total = 0.0
    for _ in range(500):
        obs, r, term, trunc, _ = env.step(algo.act(obs))
        total += r
        if term or trunc: break
    return total

report = framework.evaluate("my_controller", descriptors, scorer)
print(report.cip.psi, report.psi_param, report.psi_struct)
print(report.scm_dot)        # validated SCM (DOT format)
```

---

## Citation

If you use this code, please cite the paper (Bibtex will be added on acceptance).

## License

MIT License. See `LICENSE` for details.

## Notes on the implementation

This release prioritizes **clarity and reproducibility** over the maximum
performance reported in the paper. In particular:

- The semantic encoder is a small `sentence-transformers` model
  (`all-MiniLM-L6-v2`) rather than a fine-tuned BERT. Swap it out via
  `chronos/environment/semantic.py::SemanticEncoder`.
- The structural encoder is a 2-layer GATConv from PyTorch Geometric if
  installed, otherwise a NetworkX-based attention aggregator with identical
  interface.
- The PC algorithm is the textbook constraint-based variant from
  `causal-learn`; production deployments should consider GES or NOTEARS.
- ABR traces in `data/` are short synthetic samples that preserve the
  statistical structure of the public datasets. Pointers to the original
  Oboe / FCC / 3G / Puffer traces are provided in `docs/datasets.md`.
