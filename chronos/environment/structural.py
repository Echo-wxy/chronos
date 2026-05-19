"""Structural embedding E_g(E_k) — Policy Conduction Graph aggregator.

Section "Structural Embedding via Policy Conduction Graph" in the paper.
Implements a GAT-style attention mechanism in NumPy so this file does not
require PyTorch Geometric. If ``torch_geometric`` is installed, the
:class:`GATStructuralEncoder` automatically uses its ``GATConv`` for higher fidelity.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np


@dataclass
class PolicyConductionGraph:
    """A typed wrapper around a :class:`networkx.DiGraph` for clarity.

    Nodes carry an ``h`` attribute of shape ``(d_h,)`` — the feature vector.
    Edges carry an optional ``strength`` scalar in ``[0, 1]``.
    """

    nodes: List[str]
    edges: List[Tuple[str, str, float]]  # (u, v, strength)
    node_features: Dict[str, np.ndarray] = field(default_factory=dict)

    def to_networkx(self) -> nx.DiGraph:
        g = nx.DiGraph()
        for n in self.nodes:
            g.add_node(n, h=self.node_features.get(n, np.zeros(8)))
        for u, v, s in self.edges:
            g.add_edge(u, v, strength=float(s))
        return g


class StructuralEncoder:
    """Attention-based structural encoder over a :class:`PolicyConductionGraph`.

    Implements the GAT attention formula from the paper:

        alpha_ij = softmax_j ( LeakyReLU( a^T [ W h_i || W h_j ] ) )

    in pure NumPy. Output is the mean-pooled node embedding.
    """

    def __init__(self, in_dim: int = 8, hidden_dim: int = 32, out_dim: int = 32) -> None:
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        rng = np.random.default_rng(42)
        # Xavier-like initialisation.
        self.W = rng.standard_normal((hidden_dim, in_dim)) * np.sqrt(2.0 / in_dim)
        self.a = rng.standard_normal(2 * hidden_dim) * np.sqrt(2.0 / (2 * hidden_dim))
        self.W_out = rng.standard_normal((out_dim, hidden_dim)) * np.sqrt(2.0 / hidden_dim)

    @staticmethod
    def _leaky_relu(x: np.ndarray, slope: float = 0.2) -> np.ndarray:
        return np.where(x >= 0, x, slope * x)

    def _attention_layer(self, g: nx.DiGraph) -> np.ndarray:
        nodes = list(g.nodes)
        h = np.stack([np.asarray(g.nodes[n]["h"], dtype=float) for n in nodes])
        # Pad or truncate to in_dim.
        if h.shape[1] < self.in_dim:
            h = np.pad(h, ((0, 0), (0, self.in_dim - h.shape[1])))
        else:
            h = h[:, : self.in_dim]
        Wh = h @ self.W.T                                     # (N, hidden_dim)
        out = np.zeros_like(Wh)
        idx = {n: i for i, n in enumerate(nodes)}
        for i, ni in enumerate(nodes):
            neighbors = list(g.predecessors(ni)) + [ni]       # include self-loop
            if not neighbors:
                out[i] = Wh[i]
                continue
            scores = []
            for nj in neighbors:
                concat = np.concatenate([Wh[i], Wh[idx[nj]]])
                scores.append(self._leaky_relu(self.a @ concat))
            scores = np.asarray(scores)
            # Numerically stable softmax.
            attn = np.exp(scores - scores.max())
            attn /= attn.sum() + 1e-12
            out[i] = sum(a * Wh[idx[nj]] for a, nj in zip(attn, neighbors))
        return out

    def encode(self, graph: PolicyConductionGraph) -> np.ndarray:
        """Return a single ``out_dim`` vector summarising the graph."""
        if not graph.nodes:
            return np.zeros(self.out_dim)
        g = graph.to_networkx()
        node_h = self._attention_layer(g)
        pooled = node_h.mean(axis=0)
        return pooled @ self.W_out.T


class GATStructuralEncoder(StructuralEncoder):
    """Drop-in replacement that uses ``torch_geometric.nn.GATConv`` when present."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        try:
            import torch
            from torch_geometric.nn import GATConv  # noqa: F401

            self._has_pyg = True
        except Exception:
            self._has_pyg = False

    def encode(self, graph: PolicyConductionGraph) -> np.ndarray:
        if not self._has_pyg:
            return super().encode(graph)
        # PyG implementation kept short for reference.
        import torch
        from torch_geometric.data import Data
        from torch_geometric.nn import GATConv

        nodes = graph.nodes
        idx = {n: i for i, n in enumerate(nodes)}
        edge_index = torch.tensor(
            [[idx[u], idx[v]] for u, v, _ in graph.edges], dtype=torch.long
        ).t() if graph.edges else torch.zeros((2, 0), dtype=torch.long)
        h = torch.tensor(
            np.stack([graph.node_features.get(n, np.zeros(self.in_dim))[: self.in_dim] for n in nodes]),
            dtype=torch.float,
        )
        conv = GATConv(self.in_dim, self.out_dim, heads=1)
        with torch.no_grad():
            out = conv(h, edge_index)
        return out.mean(dim=0).numpy()
