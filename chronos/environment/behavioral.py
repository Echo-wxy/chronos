"""Behavioral embedding E_p(E_k) — probe-algorithm profiling.

Section "Behavioral Embedding via Probe Algorithm Profiling" in the paper.

Given a curated set of probe algorithms ``{A_j^probe}``, we run each in the
target environment under small stochastic perturbations and record the
mean/std of its performance score. Concatenation of those statistics across
probes, followed by min-max normalisation across all environments, gives the
behavioral embedding.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence

import numpy as np


# A probe is any callable ``(env, seed) -> float`` returning a scalar score.
Probe = Callable[[object, int], float]


@dataclass
class ProbeProfile:
    """Mean and standard deviation of a probe's score across perturbed runs."""

    name: str
    mean: float
    std: float


class BehavioralEncoder:
    """Profile ``probe`` algorithms in an environment to build ``E_p``.

    The encoder stores raw profiles for all environments it has seen so that
    min-max normalisation can be applied consistently.
    """

    def __init__(self, probes: Sequence[Probe], n_perturb: int = 3) -> None:
        if not probes:
            raise ValueError("At least one probe algorithm is required.")
        self.probes = list(probes)
        self.n_perturb = int(n_perturb)
        self._cache: Dict[str, List[ProbeProfile]] = {}  # env_key -> profiles

    # ------------------------------------------------------------------ #
    def profile(self, env, env_key: str, base_seed: int = 0) -> List[ProbeProfile]:
        """Run every probe in ``env`` with ``n_perturb`` seeds; cache the result."""
        if env_key in self._cache:
            return self._cache[env_key]
        profiles = []
        for j, probe in enumerate(self.probes):
            scores = [float(probe(env, base_seed + j * 100 + k)) for k in range(self.n_perturb)]
            profiles.append(
                ProbeProfile(
                    name=getattr(probe, "__name__", f"probe_{j}"),
                    mean=float(np.mean(scores)),
                    std=float(np.std(scores)),
                )
            )
        self._cache[env_key] = profiles
        return profiles

    # ------------------------------------------------------------------ #
    def _stack_profiles(self) -> Dict[str, np.ndarray]:
        """Return env_key -> raw mean-var vector of length 2m."""
        out: Dict[str, np.ndarray] = {}
        for k, profs in self._cache.items():
            vec = np.array([v for p in profs for v in (p.mean, p.std)])
            out[k] = vec
        return out

    def encode(self, env_key: str) -> np.ndarray:
        """Return the normalised behavioral embedding for ``env_key``.

        Normalisation is min-max across all environments currently in the cache.
        """
        if env_key not in self._cache:
            raise KeyError(f"Environment '{env_key}' has not been profiled yet.")
        raw = self._stack_profiles()
        stacked = np.stack(list(raw.values()))                # (n_env, 2m)
        lo = stacked.min(axis=0)
        hi = stacked.max(axis=0)
        span = np.where(hi - lo > 1e-12, hi - lo, 1.0)
        return (raw[env_key] - lo) / span
