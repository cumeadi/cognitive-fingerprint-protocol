from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


class ToolSelectionReason(Enum):
    DIRECT_MATCH = "direct_match"
    EXPLORATORY = "exploratory"
    FALLBACK = "fallback"
    CHAINED = "chained"


class UncertaintyType(Enum):
    FACTUAL = "factual"
    STRATEGIC = "strategic"
    SCOPE = "scope"


@dataclass
class DecisionNode:
    """A branch point where the agent chose between approaches."""
    timestamp: float
    context: str
    options_considered: List[str]
    chosen: str
    confidence: float  # 0.0–1.0

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "context": self.context,
            "options_considered": list(self.options_considered),
            "chosen": self.chosen,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DecisionNode":
        return cls(
            timestamp=data["timestamp"],
            context=data["context"],
            options_considered=data.get("options_considered") or [],
            chosen=data["chosen"],
            confidence=data["confidence"],
        )


@dataclass
class ToolSelectionEvent:
    timestamp: float
    tool_name: str
    reason: ToolSelectionReason
    input_summary: str
    success: bool

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "tool_name": self.tool_name,
            "reason": self.reason.value,
            "input_summary": self.input_summary,
            "success": self.success,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ToolSelectionEvent":
        return cls(
            timestamp=data["timestamp"],
            tool_name=data["tool_name"],
            reason=ToolSelectionReason(data["reason"]),
            input_summary=data["input_summary"],
            success=data["success"],
        )


@dataclass
class BacktrackEvent:
    timestamp: float
    from_approach: str
    to_approach: str
    trigger: str  # What caused the backtrack?

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "from_approach": self.from_approach,
            "to_approach": self.to_approach,
            "trigger": self.trigger,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BacktrackEvent":
        return cls(
            timestamp=data["timestamp"],
            from_approach=data["from_approach"],
            to_approach=data["to_approach"],
            trigger=data["trigger"],
        )


@dataclass
class UncertaintyExpression:
    timestamp: float
    uncertainty_type: UncertaintyType
    text: str  # The actual hedging language used
    resolved: bool  # Did the agent resolve it?

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "uncertainty_type": self.uncertainty_type.value,
            "text": self.text,
            "resolved": self.resolved,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "UncertaintyExpression":
        return cls(
            timestamp=data["timestamp"],
            uncertainty_type=UncertaintyType(data["uncertainty_type"]),
            text=data["text"],
            resolved=data["resolved"],
        )


@dataclass
class DecompositionNode:
    task: str
    subtasks: List[str]
    depth: int  # How deep in the task tree

    def to_dict(self) -> dict:
        return {
            "task": self.task,
            "subtasks": list(self.subtasks),
            "depth": self.depth,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DecompositionNode":
        return cls(
            task=data["task"],
            subtasks=data.get("subtasks") or [],
            depth=data["depth"],
        )


@dataclass
class CognitiveTrace:
    agent_id: str
    task_id: str
    task_description: str
    timestamp: float

    decision_nodes: List[DecisionNode] = field(default_factory=list)
    tool_selections: List[ToolSelectionEvent] = field(default_factory=list)
    backtracks: List[BacktrackEvent] = field(default_factory=list)
    uncertainty_expressions: List[UncertaintyExpression] = field(default_factory=list)
    decomposition: Optional[DecompositionNode] = None

    duration_seconds: float = 0.0
    final_outcome: str = ""  # "success" | "partial" | "failure"
    raw_output: str = ""

    def to_dict(self) -> dict:
        return {
            "agent_id": self.agent_id,
            "task_id": self.task_id,
            "task_description": self.task_description,
            "timestamp": self.timestamp,
            "decision_nodes": [n.to_dict() for n in self.decision_nodes],
            "tool_selections": [t.to_dict() for t in self.tool_selections],
            "backtracks": [b.to_dict() for b in self.backtracks],
            "uncertainty_expressions": [u.to_dict() for u in self.uncertainty_expressions],
            "decomposition": self.decomposition.to_dict() if self.decomposition else None,
            "duration_seconds": self.duration_seconds,
            "final_outcome": self.final_outcome,
            "raw_output": self.raw_output,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CognitiveTrace":
        decomp_data = data.get("decomposition")
        return cls(
            agent_id=data["agent_id"],
            task_id=data["task_id"],
            task_description=data["task_description"],
            timestamp=data["timestamp"],
            decision_nodes=[DecisionNode.from_dict(n) for n in (data.get("decision_nodes") or [])],
            tool_selections=[ToolSelectionEvent.from_dict(t) for t in (data.get("tool_selections") or [])],
            backtracks=[BacktrackEvent.from_dict(b) for b in (data.get("backtracks") or [])],
            uncertainty_expressions=[UncertaintyExpression.from_dict(u) for u in (data.get("uncertainty_expressions") or [])],
            decomposition=DecompositionNode.from_dict(decomp_data) if decomp_data else None,
            duration_seconds=data.get("duration_seconds", 0.0),
            final_outcome=data.get("final_outcome", ""),
            raw_output=data.get("raw_output", ""),
        )
