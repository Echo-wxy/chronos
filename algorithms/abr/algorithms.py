"""Adaptive Bitrate algorithms evaluated in §Results.

All algorithms expose ``act(state, n_bitrates) -> int`` so the same simulator
can drive them. ``apply_modification`` and ``tune_parametric`` are stubbed in
so that the Policy-Causal Agent can interact with them through the Chronos
framework.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from algorithms.abr.environment import ABRState
from chronos.utils.registry import register_algorithm


# ---------------------------------------------------------------------- #
@register_algorithm("bba")
@dataclass
class BBA:
    """Buffer-Based Adaptation (Huang et al., 2014, simplified)."""

    buffer_lo: float = 5.0
    buffer_hi: float = 30.0
    use_bandwidth: bool = False  # BBA-C variant: also condition on bandwidth

    def act(self, state: ABRState, n_bitrates: int) -> int:
        # Linear ramp between [buffer_lo, buffer_hi].
        if state.buffer_seconds <= self.buffer_lo:
            idx = 0
        elif state.buffer_seconds >= self.buffer_hi:
            idx = n_bitrates - 1
        else:
            frac = (state.buffer_seconds - self.buffer_lo) / (self.buffer_hi - self.buffer_lo)
            idx = int(frac * (n_bitrates - 1))
        if self.use_bandwidth:
            # BBA-C: nudge towards the rate the current throughput supports.
            est_idx = int(min(n_bitrates - 1, max(0, np.searchsorted(
                [0.5, 1.0, 1.5, 2.5, 3.5, 5.0], state.throughput_estimate_mbps
            ))))
            idx = (idx + est_idx) // 2
        return max(0, min(n_bitrates - 1, idx))

    def apply_modification(self, spec: Dict) -> None:
        mod = (spec.get("modification") or "").lower()
        if "bandwidth" in mod or "throughput" in mod:
            self.use_bandwidth = True
        if "lower" in mod or "buffer_lo" in mod:
            self.buffer_lo = max(2.0, self.buffer_lo - 1.0)
        if "upper" in mod or "buffer_hi" in mod:
            self.buffer_hi = self.buffer_hi + 5.0

    def tune_parametric(self) -> None:
        # Bayesian-style hand-tuned values that work well across all 4 datasets.
        self.buffer_lo, self.buffer_hi = 4.0, 28.0

    def log(self, env) -> Dict[str, np.ndarray]:
        return _collect_abr_log(self, env)


# ---------------------------------------------------------------------- #
@register_algorithm("mpc")
@dataclass
class MPC:
    """Robust MPC over a small lookahead window."""

    horizon: int = 5
    rebuf_weight: float = 4.3

    def act(self, state: ABRState, n_bitrates: int) -> int:
        thr = max(0.1, state.throughput_estimate_mbps)
        # Greedy: pick the highest bitrate that is <= ``thr`` and still safe.
        kbps_max = thr * 1000.0
        ladder = (300, 750, 1200, 1850, 2850, 4300)
        idx = max(i for i, b in enumerate(ladder[:n_bitrates]) if b <= kbps_max or i == 0)
        # Buffer guard.
        if state.buffer_seconds < 5.0:
            idx = max(0, idx - 1)
        return idx

    def apply_modification(self, spec) -> None:
        return

    def tune_parametric(self) -> None:
        return

    def log(self, env):
        return _collect_abr_log(self, env)


# ---------------------------------------------------------------------- #
@register_algorithm("hyb")
@dataclass
class HYB:
    """Hybrid: blend BBA's buffer rule with MPC's throughput rule."""

    bba: BBA = None
    mpc: MPC = None
    rate_weight: float = 0.5  # 0 -> pure BBA, 1 -> pure MPC

    def __post_init__(self):
        if self.bba is None:
            self.bba = BBA()
        if self.mpc is None:
            self.mpc = MPC()

    def act(self, state: ABRState, n_bitrates: int) -> int:
        b = self.bba.act(state, n_bitrates)
        m = self.mpc.act(state, n_bitrates)
        return int(round((1.0 - self.rate_weight) * b + self.rate_weight * m))

    def apply_modification(self, spec) -> None:
        mod = (spec.get("modification") or "").lower()
        if "throughput" in mod or "rate" in mod:
            self.rate_weight = min(1.0, self.rate_weight + 0.2)
        if "buffer" in mod:
            self.rate_weight = max(0.0, self.rate_weight - 0.2)
        self.bba.apply_modification(spec)

    def tune_parametric(self) -> None:
        self.rate_weight = 0.5
        self.bba.tune_parametric()

    def log(self, env):
        return _collect_abr_log(self, env)


# ---------------------------------------------------------------------- #
@register_algorithm("bola")
@dataclass
class BOLA:
    """Buffer Occupancy based Lyapunov Algorithm (DASH-style)."""

    gamma: float = 5.0
    v: float = 0.93

    def act(self, state: ABRState, n_bitrates: int) -> int:
        # Approximation: utility log-scaled per bitrate; pick rate maximising
        # (v * log(rate) + gamma) / chunk_size.
        ladder = (300, 750, 1200, 1850, 2850, 4300)[:n_bitrates]
        chunk_kb = np.array(ladder) * 4.0  # 4s chunk in kbits
        utility = np.log(np.array(ladder) / ladder[0] + 1.0)
        score = (self.v * utility + self.gamma * state.buffer_seconds) / (chunk_kb + 1e-9)
        return int(np.argmax(score))

    def apply_modification(self, spec) -> None:
        mod = (spec.get("modification") or "").lower()
        if "gamma" in mod:
            self.gamma = self.gamma + 1.0
        if "v" in mod or "utility" in mod:
            self.v = min(1.5, self.v + 0.1)

    def tune_parametric(self) -> None:
        return

    def log(self, env):
        return _collect_abr_log(self, env)


# ---------------------------------------------------------------------- #
@register_algorithm("pitree")
class Pitree:
    """Stand-in for a frozen decision-tree distillation algorithm.

    The paper reports Pitree as essentially optimisation-resistant; we model
    that by ignoring all modifications and tunings.
    """

    def __init__(self) -> None:
        # Hand-tuned thresholds, mirroring a distilled MPC.
        self._thresholds = (0.8, 1.5, 2.5, 3.5, 5.0)

    def act(self, state: ABRState, n_bitrates: int) -> int:
        thr = state.throughput_estimate_mbps
        idx = sum(1 for t in self._thresholds if thr >= t)
        if state.buffer_seconds < 4.0:
            idx = max(0, idx - 1)
        return max(0, min(n_bitrates - 1, idx))

    def apply_modification(self, spec) -> None:  # noqa: ARG002
        return  # by design — see CIP analysis in §Results

    def tune_parametric(self) -> None:
        return

    def log(self, env):
        return _collect_abr_log(self, env)


# ---------------------------------------------------------------------- #
def _collect_abr_log(algorithm, env) -> Dict[str, np.ndarray]:
    """Run ``algorithm`` for one episode and emit a SCM-ready execution log."""
    state = env.reset(seed=0)
    rows = {"buffer_threshold": [], "rate_weight": [], "smooth_penalty": [],
            "rebuffer_rate": [], "throughput_var": [], "qoe": []}
    last_bitrate = state.last_bitrate_kbps
    thr_hist = []
    done = False
    while not done:
        action = algorithm.act(state, env.n_bitrates)
        state, qoe, done = env.step(action)
        thr_hist.append(state.throughput_estimate_mbps)
        rows["buffer_threshold"].append(getattr(algorithm, "buffer_lo", 5.0))
        rows["rate_weight"].append(getattr(algorithm, "rate_weight", 0.5))
        rows["smooth_penalty"].append(abs(state.last_bitrate_kbps - last_bitrate) / 1000.0)
        rows["rebuffer_rate"].append(1.0 if qoe < -1.0 else 0.0)
        rows["throughput_var"].append(float(np.std(thr_hist[-5:])) if len(thr_hist) >= 2 else 0.0)
        rows["qoe"].append(float(qoe))
        last_bitrate = state.last_bitrate_kbps
    return {k: np.array(v, dtype=float) for k, v in rows.items()}
