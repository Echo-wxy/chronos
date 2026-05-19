"""Pluggable LLM interface for the Policy-Causal Agent.

The agent calls :meth:`LLM.generate_scm` to obtain a JSON specification of the
hypothesised SCM, and :meth:`LLM.propose_modification` to obtain a textual
description of a code-level modification grounded in the validated SCM.

Three back-ends are provided:

* :class:`MockLLM`       — deterministic, no network required (used by tests).
* :class:`AnthropicLLM`  — Claude (matches the paper).
* :class:`OpenAILLM`     — OpenAI GPT family.
"""
from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from typing import Dict, List, Optional


SCM_PROMPT_TEMPLATE = """You are assisting with causal analysis of a control algorithm.

Algorithm:        {algo_name}
Domain:           {domain}
Recent metrics:   {metrics_summary}
Environment hint: {env_hint}

Propose a Structural Causal Model (SCM) as a directed acyclic graph linking:
  - algorithmic parameters / logic blocks  (group "X"),
  - contextual environment features        (group "C"),
  - outcome metrics                        (group "Y").

Return STRICT JSON with this schema:
{{
  "nodes": [{{"name": "...", "group": "X|C|Y", "description": "..."}}, ...],
  "edges": [{{"src": "...", "dst": "...", "rationale": "..."}}, ...],
  "rationales": "free-form summary"
}}
Use at most 8 nodes and 12 edges. Do NOT include any text outside the JSON object.
"""


MODIFICATION_PROMPT_TEMPLATE = """You are proposing a code modification to algorithm `{algo_name}`.

Validated SCM (DOT format):
{scm_dot}

Identify the most influential causal pathway from X to Y, and describe ONE
concrete modification that targets that pathway. Reply in JSON:
{{
  "target_param": "...",
  "modification": "...",
  "rationale": "..."
}}
Reply with JSON only.
"""


class LLM(ABC):
    """Abstract LLM interface."""

    @abstractmethod
    def complete(self, prompt: str, *, temperature: float = 0.2) -> str:
        ...

    # ------------------------------------------------------------------ #
    def generate_scm(
        self,
        algo_name: str,
        domain: str,
        metrics_summary: str,
        env_hint: str,
        *,
        temperature: float = 0.2,
    ) -> Dict:
        prompt = SCM_PROMPT_TEMPLATE.format(
            algo_name=algo_name,
            domain=domain,
            metrics_summary=metrics_summary,
            env_hint=env_hint,
        )
        text = self.complete(prompt, temperature=temperature)
        return _safe_json(text)

    def propose_modification(
        self,
        algo_name: str,
        scm_dot: str,
        *,
        temperature: float = 0.2,
    ) -> Dict:
        prompt = MODIFICATION_PROMPT_TEMPLATE.format(algo_name=algo_name, scm_dot=scm_dot)
        text = self.complete(prompt, temperature=temperature)
        return _safe_json(text)


# ---------------------------------------------------------------------- #
def _safe_json(text: str) -> Dict:
    """Parse JSON robustly: strip code fences and locate the outer ``{...}``."""
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


# ---------------------------------------------------------------------- #
class MockLLM(LLM):
    """Deterministic template-based LLM for tests and offline runs.

    The output is conditioned on the domain string carried in the SCM prompt
    so that each domain (CartPole, ABR, scheduling) receives a modification
    whose keywords match the corresponding ``apply_modification`` dispatcher.
    The shape of the output is otherwise identical across domains, which is
    enough to exercise the full pipeline end-to-end.
    """

    # ----- Domain templates ------------------------------------------------
    _DOMAIN_TEMPLATES = {
        "cartpole": {
            "scm_nodes": [
                ("param_threshold", "X", "Decision threshold inside the controller"),
                ("context_variance", "C", "Pole-angle variance across episodes"),
                ("mediator_oscillation", "C", "Oscillation amplitude induced by the rule"),
                ("outcome_score", "Y", "Episode reward"),
            ],
            "scm_edges": [
                ("param_threshold", "mediator_oscillation",
                 "Binary rule ignores derivative; induces oscillation."),
                ("context_variance", "mediator_oscillation",
                 "Higher variance amplifies oscillation."),
                ("mediator_oscillation", "outcome_score",
                 "Sustained oscillation triggers early termination."),
            ],
            "modification": "Replace binary threshold with proportional-derivative rule "
                            "k1*x + k2*x_dot to break the oscillation pathway.",
            "target_param": "use_pd",
            "rationale": "Breaks the validated path threshold -> oscillation -> failure.",
        },
        "abr": {
            "scm_nodes": [
                ("rate_weight", "X", "Blend factor between BBA (buffer) and MPC (rate)"),
                ("buffer_size", "X", "Buffer occupancy threshold"),
                ("throughput", "C", "Recent throughput estimate"),
                ("rebuffer", "C", "Rebuffering rate"),
                ("qoe", "Y", "Quality of experience score"),
            ],
            "scm_edges": [
                ("throughput", "rate_weight", "Throughput drives bitrate choice via MPC."),
                ("rate_weight", "rebuffer", "Higher throughput weight reduces rebuffer."),
                ("buffer_size", "rebuffer", "Larger buffer absorbs throughput dips."),
                ("rebuffer", "qoe", "Rebuffering reduces QoE."),
                ("rate_weight", "qoe", "Throughput-weighted selection raises QoE."),
            ],
            "modification": "Shift the hybrid blend toward the throughput-based rule "
                            "to react faster under bandwidth shifts.",
            "target_param": "rate_weight",
            "rationale": "Validated SCM identifies throughput -> rate_weight -> qoe "
                         "as the dominant causal path.",
        },
        "scheduling": {
            "scm_nodes": [
                ("priority_rule", "X", "Job-ordering rule used by the scheduler"),
                ("dag_depth", "C", "Critical-path depth of the query DAG"),
                ("queue_length", "C", "Number of waiting stages"),
                ("makespan", "Y", "Flow completion time"),
            ],
            "scm_edges": [
                ("priority_rule", "queue_length",
                 "Short-job-first shrinks the queue under bursty load."),
                ("dag_depth", "queue_length",
                 "Deeper DAGs back up the queue."),
                ("queue_length", "makespan",
                 "Longer queues raise flow completion time."),
                ("priority_rule", "makespan",
                 "Direct effect of priority rule on FCT."),
            ],
            "modification": "Switch to shortest-remaining-time-first priority and "
                            "boost stages on the critical path of each DAG.",
            "target_param": "priority_rule",
            "rationale": "Validated SCM places priority_rule on the dominant causal path "
                         "to makespan via queue_length.",
        },
    }

    def _domain_key(self, prompt: str) -> str:
        """Look up the domain block in the prompt; default to ``cartpole``."""
        lower = prompt.lower()
        if "abr" in lower or "bitrate" in lower or "qoe" in lower:
            return "abr"
        if "schedul" in lower or "spark" in lower or "tpc-h" in lower or "dag" in lower:
            return "scheduling"
        return "cartpole"

    def complete(self, prompt: str, *, temperature: float = 0.2) -> str:
        tmpl = self._DOMAIN_TEMPLATES[self._domain_key(prompt)]

        # SCM-generation prompt (the modification prompt never contains
        # "Structural Causal Model" as a literal phrase).
        if "Structural Causal Model" in prompt:
            return json.dumps({
                "nodes": [
                    {"name": n, "group": g, "description": d}
                    for n, g, d in tmpl["scm_nodes"]
                ],
                "edges": [
                    {"src": s, "dst": d, "rationale": r}
                    for s, d, r in tmpl["scm_edges"]
                ],
                "rationales": tmpl["rationale"],
            })
        return json.dumps({
            "target_param": tmpl["target_param"],
            "modification": tmpl["modification"],
            "rationale": tmpl["rationale"],
        })


# ---------------------------------------------------------------------- #
class AnthropicLLM(LLM):
    """Claude (Anthropic) back-end. Requires ``ANTHROPIC_API_KEY``."""

    def __init__(self, model: str = "claude-3-7-sonnet-latest") -> None:
        import anthropic  # type: ignore

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set.")
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def complete(self, prompt: str, *, temperature: float = 0.2) -> str:
        message = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in message.content if getattr(b, "type", "") == "text")


# ---------------------------------------------------------------------- #
class OpenAILLM(LLM):
    """OpenAI ``chat.completions`` back-end. Requires ``OPENAI_API_KEY``."""

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        from openai import OpenAI  # type: ignore

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set.")
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def complete(self, prompt: str, *, temperature: float = 0.2) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content or ""


def get_default_llm() -> LLM:
    """Pick an LLM based on available environment variables."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return AnthropicLLM()
        except Exception:
            pass
    if os.environ.get("OPENAI_API_KEY"):
        try:
            return OpenAILLM()
        except Exception:
            pass
    return MockLLM()
