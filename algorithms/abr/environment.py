"""Lightweight Adaptive Bitrate (ABR) simulator.

Captures the dynamics needed by the paper's experiments while remaining
small enough to run in a CI environment:

* Network trace: a list of (timestamp, bandwidth_mbps) pairs.
* Bitrate ladder: a fixed set of encoding rates.
* Buffer dynamics: download time = chunk_size / throughput; new chunk
  contributes ``chunk_duration`` seconds to the buffer; the player drains it
  in real time.
* QoE: standard Pensieve-style weighted sum of bitrate utility, smoothness,
  and rebuffering penalty.

A handful of short *synthetic* traces ship with the repo for reproducibility.
The public Oboe / FCC / 3G / Puffer traces should be dropped in ``data/raw/``
and loaded via :func:`load_dataset`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


# Standard 6-rung bitrate ladder (kbps) — matches the Pensieve paper.
DEFAULT_BITRATES_KBPS: Tuple[int, ...] = (300, 750, 1200, 1850, 2850, 4300)
DEFAULT_CHUNK_SECONDS: float = 4.0
DEFAULT_BUFFER_MAX: float = 60.0
DEFAULT_CHUNK_COUNT: int = 48


# ---------------------------------------------------------------------- #
@dataclass
class ABRTrace:
    """One bandwidth trace."""

    name: str
    bandwidth_mbps: np.ndarray  # shape (T,), sampled at 1 Hz


@dataclass
class ABRState:
    """The observable state passed to the ABR algorithm at every chunk."""

    buffer_seconds: float
    last_bitrate_kbps: int
    throughput_estimate_mbps: float
    remaining_chunks: int


# ---------------------------------------------------------------------- #
class ABREnvironment:
    """Simple chunk-by-chunk ABR simulator."""

    def __init__(
        self,
        trace: ABRTrace,
        bitrates_kbps: Sequence[int] = DEFAULT_BITRATES_KBPS,
        chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
        chunk_count: int = DEFAULT_CHUNK_COUNT,
        buffer_max_seconds: float = DEFAULT_BUFFER_MAX,
        rebuffer_penalty: float = 4.3,
        smoothness_penalty: float = 1.0,
    ) -> None:
        self.trace = trace
        self.bitrates = list(bitrates_kbps)
        self.chunk_seconds = float(chunk_seconds)
        self.chunk_count = int(chunk_count)
        self.buffer_max = float(buffer_max_seconds)
        self.lambda_rebuf = float(rebuffer_penalty)
        self.lambda_smooth = float(smoothness_penalty)
        self.reset()

    def reset(self, seed: int = 0) -> ABRState:
        self._rng = np.random.default_rng(seed)
        self._chunk_idx = 0
        self._buffer = 0.0
        self._last_bitrate = self.bitrates[0]
        self._throughput_hist: List[float] = []
        self._wall_time = 0.0
        return self._observe()

    # ------------------------------------------------------------------ #
    def _bandwidth_at(self, t: float) -> float:
        """Linear interpolation into ``self.trace.bandwidth_mbps``."""
        bw = self.trace.bandwidth_mbps
        idx = int(t) % len(bw)
        return float(max(0.05, bw[idx]))

    def _observe(self) -> ABRState:
        thr = float(np.mean(self._throughput_hist[-5:])) if self._throughput_hist else 1.0
        return ABRState(
            buffer_seconds=self._buffer,
            last_bitrate_kbps=self._last_bitrate,
            throughput_estimate_mbps=thr,
            remaining_chunks=max(0, self.chunk_count - self._chunk_idx),
        )

    # ------------------------------------------------------------------ #
    def step(self, action: int) -> Tuple[ABRState, float, bool]:
        """Download one chunk at ``self.bitrates[action]``; return (obs, qoe, done)."""
        bitrate = self.bitrates[action]
        chunk_size_mb = bitrate * self.chunk_seconds / 8.0 / 1000.0  # convert kbps -> Mb
        # Drain buffer during download.
        download_time = 0.0
        bytes_remaining = chunk_size_mb
        while bytes_remaining > 1e-9:
            bw = self._bandwidth_at(self._wall_time)
            bytes_this_sec = min(bytes_remaining, bw)
            slice_time = bytes_this_sec / bw
            self._wall_time += slice_time
            download_time += slice_time
            bytes_remaining -= bytes_this_sec
            if download_time > 60.0:  # safety: 60s per chunk cap
                break

        # Buffer dynamics.
        rebuf = max(0.0, download_time - self._buffer)
        self._buffer = max(0.0, self._buffer - download_time) + self.chunk_seconds
        self._buffer = min(self._buffer, self.buffer_max)

        # QoE: linear utility - rebuf penalty - smoothness penalty.
        utility = bitrate / 1000.0
        smooth = abs(bitrate - self._last_bitrate) / 1000.0
        qoe = utility - self.lambda_rebuf * rebuf - self.lambda_smooth * smooth

        # Throughput estimate for the next step.
        self._throughput_hist.append(chunk_size_mb / max(download_time, 1e-3))
        self._last_bitrate = bitrate
        self._chunk_idx += 1
        done = self._chunk_idx >= self.chunk_count
        return self._observe(), float(qoe), bool(done)

    # ------------------------------------------------------------------ #
    @property
    def n_bitrates(self) -> int:
        return len(self.bitrates)


# ---------------------------------------------------------------------- #
def evaluate_abr_algorithm(algorithm, env: ABREnvironment, seed: int = 0) -> float:
    """Roll out an ABR algorithm in ``env`` and return the cumulative QoE."""
    state = env.reset(seed=seed)
    total = 0.0
    done = False
    while not done:
        action = int(algorithm.act(state, env.n_bitrates))
        state, qoe, done = env.step(action)
        total += qoe
    return total


# ---------------------------------------------------------------------- #
def _synthetic_trace(name: str, mean_mbps: float, std_mbps: float, length: int = 240, seed: int = 0) -> ABRTrace:
    rng = np.random.default_rng(seed)
    bw = np.clip(rng.normal(mean_mbps, std_mbps, size=length), 0.05, None)
    return ABRTrace(name=name, bandwidth_mbps=bw)


# Small built-in dataset for offline tests. Replace with the public traces
# in ``data/raw/`` for full reproducibility.
BUILTIN_TRACES: Dict[str, List[ABRTrace]] = {
    "oboe":   [_synthetic_trace("oboe",   2.0, 0.5, seed=1),  _synthetic_trace("oboe",   2.0, 0.5, seed=2)],
    "fcc":    [_synthetic_trace("fcc",    3.0, 1.0, seed=3),  _synthetic_trace("fcc",    3.0, 1.0, seed=4)],
    "3g":     [_synthetic_trace("3g",     1.0, 0.6, seed=5),  _synthetic_trace("3g",     1.0, 0.6, seed=6)],
    "puffer": [_synthetic_trace("puffer", 4.0, 2.0, seed=7),  _synthetic_trace("puffer", 4.0, 2.0, seed=8)],
}


def load_dataset(name: str, root: Optional[Path] = None) -> List[ABRTrace]:
    """Load all traces for ``name``.

    Looks for ``{root}/{name}/*.csv`` first (one timestamp,bandwidth_mbps row
    per line); falls back to the synthetic traces shipped with the repo.
    """
    if root is not None and (root / name).is_dir():
        out = []
        for csv in sorted((root / name).glob("*.csv")):
            arr = np.loadtxt(csv, delimiter=",")
            out.append(ABRTrace(name=csv.stem, bandwidth_mbps=arr[:, 1]))
        if out:
            return out
    if name not in BUILTIN_TRACES:
        raise KeyError(f"Unknown ABR dataset '{name}'. Known: {list(BUILTIN_TRACES)}")
    return BUILTIN_TRACES[name]
