from __future__ import annotations

import re
import time
from typing import List, Optional, Set

from cfp.trace.schema import (
    CognitiveTrace, DecisionNode, ToolSelectionEvent, BacktrackEvent,
    UncertaintyExpression, DecompositionNode,
    ToolSelectionReason, UncertaintyType,
)

_BACKTRACK_RE = re.compile(
    r"\b(actually|let me reconsider|wait[,.]|hmm[,.]|on second thought|"
    r"scratch that|let me try|let me rethink|going back)\b",
    re.IGNORECASE,
)

_UNCERTAINTY_RE = re.compile(
    r"\b(i'm not sure|it's unclear|this might|this could|"
    r"i'm uncertain|unclear whether|not certain|hard to say|"
    r"it depends|may or may not)\b",
    re.IGNORECASE,
)

_OPTION_PATTERN = re.compile(
    r"(?:option[s]?\s*[:\-]?\s*|alternatively[,]?\s*|(?:i could|we could)\s+)"
    r"(.{5,120})",
    re.IGNORECASE,
)
_CHOSEN_PATTERN = re.compile(
    r"(?:i(?:'ll| will) (?:go with|choose|use|try)|"
    r"(?:best|better) (?:approach|option) is|"
    r"(?:decided?|choosing) to)\s+(.{5,120})",
    re.IGNORECASE,
)

_NUMBERED_STEP_RE = re.compile(r"^\s*(\d+)[.)]\s+(.+)$", re.MULTILINE)
_BULLET_STEP_RE = re.compile(r"^\s*[-*•]\s+(.+)$", re.MULTILINE)

_STOP_REASON_MAP = {
    "end_turn": "success",
    "tool_use": "partial",
    "max_tokens": "partial",
}


class ManualAdapter:
    """Construct CognitiveTraces programmatically from dicts. Used in examples and tests."""

    def from_dict(self, data: dict) -> CognitiveTrace:
        return CognitiveTrace.from_dict(data)


class ClaudeAdapter:
    """Parse Claude API responses (with extended thinking) into CognitiveTraces."""

    def parse_response(
        self, response: dict, agent_id: str, task_id: str
    ) -> CognitiveTrace:
        """Parse a full Claude API response dict into a CognitiveTrace."""
        ts = time.time()
        content = response.get("content") or []

        decision_nodes: List[DecisionNode] = []
        tool_selections: List[ToolSelectionEvent] = []
        backtracks: List[BacktrackEvent] = []
        uncertainty_expressions: List[UncertaintyExpression] = []
        raw_text_parts: List[str] = []

        seen_tools: Set[str] = set()
        last_thinking_uncertain = False

        for block in content:
            btype = block.get("type", "")
            if btype == "thinking":
                thinking_text = block.get("thinking", "")
                last_thinking_uncertain = bool(_UNCERTAINTY_RE.search(thinking_text))
                decision_nodes.extend(self.parse_thinking_block(thinking_text))
                backtracks.extend(self.detect_backtrack(thinking_text))
                uncertainty_expressions.extend(self.detect_uncertainty(thinking_text))
            elif btype == "tool_use":
                tool_selections.append(
                    self._parse_tool_use(block, ts, seen_tools, last_thinking_uncertain)
                )
                last_thinking_uncertain = False
            elif btype == "text":
                raw_text = block.get("text", "")
                raw_text_parts.append(raw_text)
                backtracks.extend(self.detect_backtrack(raw_text))
                uncertainty_expressions.extend(self.detect_uncertainty(raw_text))

        raw_output = "\n".join(raw_text_parts)
        decomposition = self._extract_decomposition(raw_output)

        stop_reason = response.get("stop_reason", "")
        final_outcome = _STOP_REASON_MAP.get(stop_reason, "partial")

        task_description = (
            response.get("task_description")
            or response.get("system")
            or ""
        )

        return CognitiveTrace(
            agent_id=agent_id,
            task_id=task_id,
            task_description=task_description,
            timestamp=ts,
            decision_nodes=decision_nodes,
            tool_selections=tool_selections,
            backtracks=backtracks,
            uncertainty_expressions=uncertainty_expressions,
            decomposition=decomposition,
            duration_seconds=0.0,
            final_outcome=final_outcome,
            raw_output=raw_output,
        )

    def parse_thinking_block(self, thinking_text: str) -> List[DecisionNode]:
        """Extract one DecisionNode per decision-bearing paragraph in the thinking block."""
        nodes: List[DecisionNode] = []
        ts = time.time()

        paragraphs = [p.strip() for p in thinking_text.split("\n\n") if p.strip()]
        if not paragraphs:
            paragraphs = [thinking_text]

        for para in paragraphs:
            options_found = _OPTION_PATTERN.findall(para)
            chosen_matches = _CHOSEN_PATTERN.findall(para)

            if not (options_found or chosen_matches):
                continue

            chosen = chosen_matches[0].strip() if chosen_matches else "proceed with analysis"
            node = DecisionNode(
                timestamp=ts,
                context=para[:120].replace("\n", " "),
                options_considered=[o.strip()[:80] for o in options_found[:4]],
                chosen=chosen[:80],
                confidence=self._estimate_confidence(para),
            )
            nodes.append(node)

        return nodes

    def detect_backtrack(self, text: str) -> List[BacktrackEvent]:
        backtracks: List[BacktrackEvent] = []
        ts = time.time()
        for match in _BACKTRACK_RE.finditer(text):
            start = max(0, match.start() - 60)
            end = min(len(text), match.end() + 60)
            context = text[start:end].replace("\n", " ").strip()
            backtracks.append(
                BacktrackEvent(
                    timestamp=ts,
                    from_approach=context[:60],
                    to_approach="reconsidering",
                    trigger=match.group(0),
                )
            )
        return backtracks

    def detect_uncertainty(self, text: str) -> List[UncertaintyExpression]:
        expressions: List[UncertaintyExpression] = []
        ts = time.time()
        for match in _UNCERTAINTY_RE.finditer(text):
            start = max(0, match.start() - 20)
            end = min(len(text), match.end() + 60)
            snippet = text[start:end].replace("\n", " ").strip()

            lower = snippet.lower()
            if any(w in lower for w in ("scope", "boundaries", "task", "what to")):
                utype = UncertaintyType.SCOPE
            elif any(w in lower for w in ("approach", "strategy", "how to", "method")):
                utype = UncertaintyType.STRATEGIC
            else:
                utype = UncertaintyType.FACTUAL

            expressions.append(
                UncertaintyExpression(
                    timestamp=ts,
                    uncertainty_type=utype,
                    text=snippet[:120],
                    resolved=False,
                )
            )
        return expressions

    @staticmethod
    def _estimate_confidence(text: str) -> float:
        """Lower confidence when text contains hedging or backtrack language."""
        hedge_count = len(_UNCERTAINTY_RE.findall(text))
        backtrack_count = len(_BACKTRACK_RE.findall(text))
        penalty = min(0.5, (hedge_count + backtrack_count) * 0.08)
        return max(0.3, 0.9 - penalty)

    def _parse_tool_use(
        self,
        block: dict,
        ts: float,
        seen_tools: Set[str],
        last_thinking_uncertain: bool,
    ) -> ToolSelectionEvent:
        name = block.get("name", "unknown_tool")
        input_data = block.get("input") or {}
        input_summary = str(input_data)[:120]

        if name in seen_tools:
            reason = ToolSelectionReason.FALLBACK
        elif last_thinking_uncertain:
            reason = ToolSelectionReason.EXPLORATORY
        else:
            reason = ToolSelectionReason.DIRECT_MATCH

        seen_tools.add(name)

        return ToolSelectionEvent(
            timestamp=ts,
            tool_name=name,
            reason=reason,
            input_summary=input_summary,
            success=True,
        )

    def _extract_decomposition(self, text: str) -> Optional[DecompositionNode]:
        numbered = _NUMBERED_STEP_RE.findall(text)
        if numbered:
            subtasks = [step.strip() for _, step in numbered[:8]]
            return DecompositionNode(task="extracted_task", subtasks=subtasks, depth=0)

        bullets = _BULLET_STEP_RE.findall(text)
        if bullets:
            subtasks = [s.strip() for s in bullets[:8]]
            return DecompositionNode(task="extracted_task", subtasks=subtasks, depth=0)

        return None
