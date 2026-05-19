"""Structural Causal Model (SCM) data structures.

Mirrors the JSON schema the Policy-Causal Agent emits:
nodes are grouped into algorithmic (X), contextual (C), and outcome (Y) sets;
edges carry a one-sentence causal rationale and an optional ``p_value`` after
validation against execution traces.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx


@dataclass
class SCMNode:
    name: str
    group: str  # "X" (algorithmic), "C" (context), or "Y" (outcome)
    description: str = ""


@dataclass
class SCMEdge:
    src: str
    dst: str
    rationale: str = ""
    p_value: Optional[float] = None
    retained: bool = True   # set by the validation step


@dataclass
class SCM:
    """A typed wrapper around a directed acyclic graph."""

    nodes: List[SCMNode] = field(default_factory=list)
    edges: List[SCMEdge] = field(default_factory=list)

    # ------------------------------------------------------------------ #
    def add_node(self, name: str, group: str, description: str = "") -> None:
        if group not in ("X", "C", "Y"):
            raise ValueError(f"group must be one of X, C, Y; got {group!r}")
        self.nodes.append(SCMNode(name=name, group=group, description=description))

    def add_edge(self, src: str, dst: str, rationale: str = "") -> None:
        names = {n.name for n in self.nodes}
        if src not in names or dst not in names:
            raise KeyError(f"Edge endpoints must be declared as nodes: {src} -> {dst}")
        self.edges.append(SCMEdge(src=src, dst=dst, rationale=rationale))

    # ------------------------------------------------------------------ #
    def to_networkx(self) -> nx.DiGraph:
        g = nx.DiGraph()
        for n in self.nodes:
            g.add_node(n.name, group=n.group, description=n.description)
        for e in self.edges:
            if e.retained:
                g.add_edge(e.src, e.dst, rationale=e.rationale, p_value=e.p_value)
        return g

    def is_acyclic(self) -> bool:
        return nx.is_directed_acyclic_graph(self.to_networkx())

    def to_dot(self) -> str:
        """Render the SCM as Graphviz DOT for inclusion in reports."""
        lines = ["digraph SCM {", '  rankdir=LR;']
        color = {"X": "lightblue", "C": "lightgray", "Y": "lightyellow"}
        for n in self.nodes:
            lines.append(
                f'  "{n.name}" [shape=box, style=filled, fillcolor={color.get(n.group, "white")}];'
            )
        for e in self.edges:
            if not e.retained:
                continue
            label = ""
            if e.p_value is not None:
                label = f' [label="p={e.p_value:.3g}"]'
            lines.append(f'  "{e.src}" -> "{e.dst}"{label};')
        lines.append("}")
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    @classmethod
    def from_dict(cls, spec: Dict) -> "SCM":
        """Construct an SCM from the JSON schema produced by the LLM prompt."""
        scm = cls()
        for nd in spec.get("nodes", []):
            scm.add_node(nd["name"], nd["group"], nd.get("description", ""))
        for ed in spec.get("edges", []):
            scm.add_edge(ed["src"], ed["dst"], ed.get("rationale", ""))
        return scm
