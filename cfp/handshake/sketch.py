from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

from cfp.fingerprint.fingerprint import ConstitutionalFingerprint


@dataclass
class ReasoningSketch:
    """Compressed snapshot of an agent's approach to a specific problem.

    Unlike the ConstitutionalFingerprint (stable/constitutional), the sketch
    is contextual and ephemeral — generated just-in-time for a handshake.
    Analogous to the honeybee waggle dance: a live signal about current
    foraging direction, not a permanent record of the bee's history.
    """
    agent_id: str
    problem_context: str
    approach_summary: str
    key_assumptions: List[str]
    preferred_tools: List[str]
    uncertainty_flags: List[str]
    estimated_steps: int
    generated_at: float

    def to_dict(self) -> dict:
        return {
            "agent_id": self.agent_id,
            "problem_context": self.problem_context,
            "approach_summary": self.approach_summary,
            "key_assumptions": list(self.key_assumptions),
            "preferred_tools": list(self.preferred_tools),
            "uncertainty_flags": list(self.uncertainty_flags),
            "estimated_steps": self.estimated_steps,
            "generated_at": self.generated_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ReasoningSketch":
        return cls(
            agent_id=data["agent_id"],
            problem_context=data["problem_context"],
            approach_summary=data["approach_summary"],
            key_assumptions=data.get("key_assumptions") or [],
            preferred_tools=data.get("preferred_tools") or [],
            uncertainty_flags=data.get("uncertainty_flags") or [],
            estimated_steps=data["estimated_steps"],
            generated_at=data["generated_at"],
        )


class SketchGenerator:
    """Generate a ReasoningSketch from a fingerprint + problem context.

    V1 uses template-based generation — fully deterministic, no API calls.
    The `anthropic_client` parameter is kept for forward-compatibility with
    a future live-API variant but is not used here.
    """

    def __init__(self, anthropic_client=None):
        self._client = anthropic_client  # unused in template mode

    def generate(
        self,
        fingerprint: ConstitutionalFingerprint,
        problem_context: str,
    ) -> ReasoningSketch:
        """Generate a ReasoningSketch deterministically from fingerprint features."""
        f = fingerprint.features

        approach_parts = []
        assumptions = []
        uncertainty_flags = []

        # Decomposition style
        depth_mean = f.get("decomposition_depth_mean", 0.0)
        breadth_mean = f.get("decomposition_breadth_mean", 0.0)
        if depth_mean > 1.5:
            approach_parts.append("structured multi-level decomposition of the problem")
            assumptions.append("Problem can be broken into well-defined sub-tasks")
        else:
            approach_parts.append("direct problem-solving without deep sub-task breakdown")

        # Tool chaining
        if f.get("tool_chaining_rate", 0.0) > 0.5:
            approach_parts.append("chaining multiple tools sequentially to build up the answer")
            assumptions.append("Tool outputs can be reliably piped into subsequent tools")

        # Backtracking tendency
        if f.get("backtrack_rate", 0.0) > 0.3:
            approach_parts.append("iterative exploration with willingness to backtrack and revise")
        else:
            approach_parts.append("forward-only execution with minimal revision")

        # Confidence and decision style
        conf_mean = f.get("decision_confidence_mean", 0.0)
        if conf_mean > 0.7:
            approach_parts.append("high-confidence decision-making at each branch point")
            assumptions.append("Sufficient context is available to make decisive choices")
        else:
            approach_parts.append("cautious decision-making with explicit uncertainty tracking")

        # Uncertainty expression
        unc_rate = f.get("uncertainty_expression_rate", 0.0)
        if unc_rate > 0.4:
            uncertainty_flags.append("Ambiguity in problem scope may require clarification")
            uncertainty_flags.append("Some intermediate results may need verification")

        if f.get("uncertainty_type_distribution", 0.0) > 0.5:
            uncertainty_flags.append("Scope uncertainty is dominant — task boundaries unclear")

        # Exploratory tool use
        if f.get("tool_selection_exploratory_rate", 0.0) > 0.3:
            approach_parts.append("exploratory tool selection when initial approach is unclear")

        approach_summary = (
            f"For '{problem_context}': " + "; ".join(approach_parts) + "."
        )

        # preferred_tools: parse "tools:t1,t2" from notes
        preferred_tools = _parse_tools_from_notes(fingerprint.notes)

        # estimated_steps: at least 1, based on decomposition shape
        estimated_steps = max(1, round(max(depth_mean, 1.0) * max(breadth_mean, 1.0)))

        return ReasoningSketch(
            agent_id=fingerprint.agent_id,
            problem_context=problem_context,
            approach_summary=approach_summary,
            key_assumptions=assumptions,
            preferred_tools=preferred_tools,
            uncertainty_flags=uncertainty_flags,
            estimated_steps=estimated_steps,
            generated_at=time.time(),
        )

    def _build_prompt(
        self,
        fingerprint: ConstitutionalFingerprint,
        problem_context: str,
    ) -> str:
        """Prompt template for future live-API variant.

        Kept for API compatibility; not used in template mode.
        """
        features_str = "\n".join(f"  {k}: {v:.4f}" for k, v in sorted(fingerprint.features.items()))
        return (
            f"You are reasoning as agent '{fingerprint.agent_id}' with the following "
            f"cognitive profile:\n{features_str}\n\n"
            f"Problem context: {problem_context}\n\n"
            "Generate a ReasoningSketch JSON with fields: agent_id, problem_context, "
            "approach_summary, key_assumptions, preferred_tools, uncertainty_flags, "
            "estimated_steps, generated_at."
        )


def _parse_tools_from_notes(notes: str) -> List[str]:
    """Parse 'tools:t1,t2,t3' prefix from fingerprint notes field."""
    if not notes:
        return []
    for part in notes.split(";"):
        part = part.strip()
        if part.startswith("tools:"):
            raw = part[len("tools:"):]
            return [t.strip() for t in raw.split(",") if t.strip()]
    return []
