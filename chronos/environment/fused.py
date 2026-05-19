"""Fused environment embedding V*(E_k) and pairwise affinity.

Section "Fused Environment Embedding" and the affinity formula

    Aff(E_i, E_t) = cos(V*(E_i), V*(E_t))

in the paper.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from chronos.environment.behavioral import BehavioralEncoder
from chronos.environment.semantic import PolicyText, SemanticEncoder
from chronos.environment.structural import PolicyConductionGraph, StructuralEncoder


@dataclass
class EnvironmentDescriptor:
    """Everything Chronos needs to embed an environment."""

    key: str
    env: object
    policy_text: PolicyText
    graph: PolicyConductionGraph


def _project(x: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Linear projection to the common embedding dim. ``W`` shape: (d_out, d_in)."""
    if x.size == 0:
        return np.zeros(W.shape[0])
    if x.shape[0] != W.shape[1]:
        # Pad / truncate so the projection is always well-defined.
        if x.shape[0] < W.shape[1]:
            x = np.pad(x, (0, W.shape[1] - x.shape[0]))
        else:
            x = x[: W.shape[1]]
    return W @ x


class FusedEnvironmentEncoder:
    """Combine semantic, structural, and behavioral encoders into ``V*(E_k)``.

    Projection weights ``W_s``, ``W_g``, ``W_p`` are deterministic-random by
    default; supply pre-trained weights via :meth:`set_projections` to match
    the paper.
    """

    def __init__(
        self,
        semantic: SemanticEncoder,
        structural: StructuralEncoder,
        behavioral: BehavioralEncoder,
        embedding_dim: int = 128,
        weights=(1.0, 1.0, 1.0),
    ) -> None:
        self.semantic = semantic
        self.structural = structural
        self.behavioral = behavioral
        self.d = int(embedding_dim)
        rng = np.random.default_rng(7)
        # The behavioral encoder's output dim is 2 * n_probes; we use a placeholder
        # for the structural / semantic / behavioral projection input dims and
        # rely on the ``_project`` helper to pad / truncate as needed.
        self.W_s = rng.standard_normal((self.d, semantic.out_dim)) / np.sqrt(semantic.out_dim)
        self.W_g = rng.standard_normal((self.d, structural.out_dim)) / np.sqrt(structural.out_dim)
        self.W_p = rng.standard_normal((self.d, 2 * len(behavioral.probes))) / np.sqrt(
            2 * len(behavioral.probes)
        )
        self.weights = tuple(float(w) for w in weights)

    def set_projections(self, W_s: np.ndarray, W_g: np.ndarray, W_p: np.ndarray) -> None:
        """Replace the random projections with pre-trained ones."""
        self.W_s, self.W_g, self.W_p = W_s, W_g, W_p

    # ------------------------------------------------------------------ #
    def encode(self, desc: EnvironmentDescriptor, *, seed: int = 0) -> np.ndarray:
        """Return ``V*(E_k)``."""
        E_s = self.semantic.encode(desc.policy_text)
        E_g = self.structural.encode(desc.graph)
        # Behavioral encoder needs to have profiled this env at least once.
        self.behavioral.profile(desc.env, desc.key, base_seed=seed)
        E_p = self.behavioral.encode(desc.key)

        w_s, w_g, w_p = self.weights
        v = (
            w_s * _project(E_s, self.W_s)
            + w_g * _project(E_g, self.W_g)
            + w_p * _project(E_p, self.W_p)
        )
        return v

    # ------------------------------------------------------------------ #
    @staticmethod
    def affinity(v1: np.ndarray, v2: np.ndarray) -> float:
        """Cosine similarity between two fused embeddings, clamped to [-1, 1]."""
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 < 1e-12 or n2 < 1e-12:
            return 0.0
        return float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
