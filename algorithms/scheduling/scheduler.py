"""Lightweight Spark TPC-H scheduling simulator.

DAG nodes represent stages; edges represent stage dependencies. Each node
carries an estimated duration and a resource request (CPU, memory). A
scheduler decides, at each step, which ready node to dispatch to which of
the available executors.

Algorithms:

* SJF   — shortest-job-first by stage duration
* FIFO  — submission-order
* MF    — Most-Fit: pack the largest job that fits the current free resources
* Tetris— combined CPU + memory packing
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from chronos.utils.registry import register_algorithm


@dataclass
class Stage:
    name: str
    duration_s: float
    cpu: int = 1
    mem_gb: float = 1.0


@dataclass
class Query:
    name: str
    stages: List[Stage]
    edges: List[Tuple[str, str]]  # (parent, child)

    def predecessors(self) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {s.name: [] for s in self.stages}
        for p, c in self.edges:
            out[c].append(p)
        return out


@dataclass
class Cluster:
    n_executors: int = 4
    cpu_per_executor: int = 2
    mem_per_executor_gb: float = 4.0


# ---------------------------------------------------------------------- #
def _sample_tpch_queries(seed: int = 0, n_queries: int = 6) -> List[Query]:
    """Generate a small mix of TPC-H-like DAGs."""
    rng = np.random.default_rng(seed)
    queries = []
    for q in range(n_queries):
        n_stages = int(rng.integers(3, 7))
        stages = [
            Stage(
                name=f"q{q}_s{i}",
                duration_s=float(rng.uniform(2.0, 10.0)),
                cpu=int(rng.integers(1, 3)),
                mem_gb=float(rng.uniform(0.5, 2.0)),
            )
            for i in range(n_stages)
        ]
        edges = []
        for i in range(1, n_stages):
            parent = stages[int(rng.integers(0, i))].name
            edges.append((parent, stages[i].name))
        queries.append(Query(name=f"q{q}", stages=stages, edges=edges))
    return queries


# ---------------------------------------------------------------------- #
class SchedulingEnvironment:
    """Event-driven simulator returning average flow completion time (FCT)."""

    def __init__(self, cluster: Optional[Cluster] = None, seed: int = 0, n_queries: int = 6) -> None:
        self.cluster = cluster or Cluster()
        self.seed = seed
        self.n_queries = n_queries
        self.reset(seed)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = seed
        self.queries = _sample_tpch_queries(seed=self.seed, n_queries=self.n_queries)
        self.predecessors = {
            (q.name, s.name): list(q.predecessors()[s.name])
            for q in self.queries for s in q.stages
        }
        self.stage_lookup = {(q.name, s.name): s for q in self.queries for s in q.stages}
        self.finished: set = set()
        self.running: List[Tuple[float, str, str]] = []  # (finish_time, q_name, s_name)
        self.time = 0.0
        # Pool of free executor capacity.
        self.free_cpu = self.cluster.n_executors * self.cluster.cpu_per_executor
        self.free_mem = self.cluster.n_executors * self.cluster.mem_per_executor_gb
        self.completion_time: Dict[str, float] = {}

    # ------------------------------------------------------------------ #
    def _ready_stages(self) -> List[Tuple[str, str]]:
        ready = []
        for (qn, sn), preds in self.predecessors.items():
            if (qn, sn) in self.finished or any(any(rt[1] == qn and rt[2] == sn for rt in self.running)
                                                for _ in [0]):
                continue
            if any(rt[1] == qn and rt[2] == sn for rt in self.running):
                continue
            if all((qn, p) in self.finished for p in preds):
                ready.append((qn, sn))
        return ready

    def step(self, algorithm) -> None:
        """Dispatch as many ready stages as possible, then advance time."""
        ready = self._ready_stages()
        # Ask the algorithm for an ordering.
        ordering = algorithm.order(self, ready)
        for qn, sn in ordering:
            stage = self.stage_lookup[(qn, sn)]
            if stage.cpu <= self.free_cpu and stage.mem_gb <= self.free_mem:
                self.free_cpu -= stage.cpu
                self.free_mem -= stage.mem_gb
                heapq.heappush(self.running, (self.time + stage.duration_s, qn, sn))
        # Advance time to next completion.
        if self.running:
            t, qn, sn = heapq.heappop(self.running)
            self.time = t
            self.finished.add((qn, sn))
            stage = self.stage_lookup[(qn, sn)]
            self.free_cpu += stage.cpu
            self.free_mem += stage.mem_gb
            # If this was the last stage of the query, record completion.
            if all((qn, s.name) in self.finished
                   for s in next(q for q in self.queries if q.name == qn).stages):
                self.completion_time[qn] = self.time

    def done(self) -> bool:
        return len(self.finished) == sum(len(q.stages) for q in self.queries)

    def avg_fct(self) -> float:
        if not self.completion_time:
            return 0.0
        return float(np.mean(list(self.completion_time.values())))


# ---------------------------------------------------------------------- #
def run_scheduler(algorithm, env: Optional[SchedulingEnvironment] = None, seed: int = 0) -> float:
    """Convenience wrapper: run ``algorithm`` until completion; return avg FCT."""
    env = env or SchedulingEnvironment(seed=seed)
    env.reset(seed)
    for _ in range(10_000):
        if env.done():
            break
        env.step(algorithm)
    return env.avg_fct()


# ---------------------------------------------------------------------- #
# Algorithms
# ---------------------------------------------------------------------- #
@register_algorithm("sjf")
class SJF:
    """Shortest-Job-First by stage duration."""

    def order(self, env: SchedulingEnvironment, ready):
        return sorted(ready, key=lambda x: env.stage_lookup[x].duration_s)

    def apply_modification(self, spec) -> None:
        return

    def tune_parametric(self) -> None:
        return

    def log(self, env):
        return {"dummy": np.array([1.0])}


@register_algorithm("fifo")
class FIFO:
    def order(self, env, ready):
        return ready  # original submission order

    def apply_modification(self, spec) -> None:
        return

    def tune_parametric(self) -> None:
        return

    def log(self, env):
        return {"dummy": np.array([1.0])}


@register_algorithm("mf")
class MostFit:
    """Most-Fit: dispatch the largest fitting job first."""

    def order(self, env, ready):
        # Prefer the stage whose CPU+mem demand is closest to free capacity.
        def cost(x):
            s = env.stage_lookup[x]
            return -(s.cpu + s.mem_gb)
        return sorted(ready, key=cost)

    def apply_modification(self, spec) -> None:
        return

    def tune_parametric(self) -> None:
        return

    def log(self, env):
        return {"dummy": np.array([1.0])}


@register_algorithm("tetris")
class Tetris:
    """Combined CPU + memory packing score."""

    def order(self, env, ready):
        def score(x):
            s = env.stage_lookup[x]
            cpu_frac = s.cpu / max(1, env.free_cpu)
            mem_frac = s.mem_gb / max(1e-6, env.free_mem)
            return -(cpu_frac + mem_frac)  # bigger -> better packing
        return sorted(ready, key=score)

    def apply_modification(self, spec) -> None:
        return

    def tune_parametric(self) -> None:
        return

    def log(self, env):
        return {"dummy": np.array([1.0])}
