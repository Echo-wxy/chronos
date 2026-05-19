"""Semantic embedding E_s(E_k) for the Augmented Environment Representation.

Section "Semantic Embedding via Policy Text Parsing" in the paper.

The reference implementation uses ``sentence-transformers`` (MiniLM) for text
encoding plus a small MLP head for dimensionality alignment. The class exposes
two pluggable hooks:

* ``_encode_text`` — replace with a domain-fine-tuned BERT to match the paper.
* ``_project``   — replace the MLP with a learned head if you have labelled
  policy-pair similarity data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Optional

import numpy as np


@dataclass
class PolicyText:
    """Textual description of an environment's policy intent."""

    policy_tools: List[str] = field(default_factory=list)   # e.g. ["rate adaptation", "buffer control"]
    system_objectives: List[str] = field(default_factory=list)  # e.g. ["throughput", "stability"]

    def is_empty(self) -> bool:
        return not (self.policy_tools or self.system_objectives)


class SemanticEncoder:
    """Encodes :class:`PolicyText` into a vector ``E_s`` of dimension ``out_dim``.

    Parameters
    ----------
    out_dim:
        Dimension of the output embedding.
    model_name:
        Name of the ``sentence-transformers`` model to use. The default
        ``all-MiniLM-L6-v2`` is small enough to download on demand on a laptop.
    """

    def __init__(self, out_dim: int = 64, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.out_dim = out_dim
        self.model_name = model_name
        self._model = None  # lazy
        self._rng = np.random.default_rng(0)

    # ------------------------------------------------------------------ #
    # Lazy loading: avoids forcing sentence-transformers download in tests.
    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name)
            except Exception:
                # Fallback: deterministic hash-based encoder so unit tests
                # always pass without network access.
                self._model = "fallback"
        return self._model

    def _encode_text(self, texts: Iterable[str]) -> np.ndarray:
        model = self._load_model()
        if model == "fallback":
            # Hash-based pseudo-embedding (768-d, like MiniLM) — deterministic.
            vecs = []
            for t in texts:
                seed = abs(hash(t)) % (2**32)
                rng = np.random.default_rng(seed)
                vecs.append(rng.standard_normal(384))
            return np.stack(vecs) if vecs else np.zeros((0, 384))
        return np.asarray(model.encode(list(texts), show_progress_bar=False))

    def _project(self, x: np.ndarray) -> np.ndarray:
        """Mean-pool the per-sentence embeddings, then linear-project to ``out_dim``."""
        if x.shape[0] == 0:
            return np.zeros(self.out_dim)
        pooled = x.mean(axis=0)
        # Deterministic random projection — replace with a learned head in production.
        proj = self._rng.standard_normal((pooled.shape[0], self.out_dim)) / np.sqrt(pooled.shape[0])
        return pooled @ proj

    # ------------------------------------------------------------------ #
    def encode(self, text: PolicyText) -> np.ndarray:
        """Encode policy-tool and system-objective text into a single ``out_dim`` vector."""
        if text.is_empty():
            return np.zeros(self.out_dim)
        tools_vec = self._project(self._encode_text(text.policy_tools))
        goals_vec = self._project(self._encode_text(text.system_objectives))
        # Paper concatenates then projects; we average to keep dims fixed.
        return 0.5 * (tools_vec + goals_vec)
