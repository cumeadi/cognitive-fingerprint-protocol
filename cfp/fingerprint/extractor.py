from __future__ import annotations

import math
from typing import Dict, List

from cfp.trace.schema import (
    CognitiveTrace, ToolSelectionReason, UncertaintyType,
)

# Exact feature names — these tie to the white paper and must not be renamed.
FINGERPRINT_FEATURES = [
    "decomposition_depth_mean",
    "decomposition_breadth_mean",
    "decomposition_recursion_rate",
    "decision_options_considered_mean",
    "decision_confidence_mean",
    "decision_confidence_variance",
    "tool_selection_exploratory_rate",
    "tool_selection_fallback_rate",
    "tool_chaining_rate",
    "tool_variety_index",
    "uncertainty_expression_rate",
    "uncertainty_resolution_rate",
    "uncertainty_type_distribution",
    "uncertainty_factual_rate",
    "uncertainty_strategic_rate",
    "backtrack_rate",
    "backtrack_depth",
    "task_success_rate",
    "avg_duration_seconds",
    "output_verbosity",
]


def _safe_div(num: float, denom: float, default: float = 0.0) -> float:
    return num / denom if denom != 0 else default


class FeatureExtractor:
    """Extract a feature vector from a collection of CognitiveTraces.

    Minimum 3 traces recommended; 10+ for stability.
    """

    def extract(self, traces: List[CognitiveTrace]) -> Dict[str, float]:
        """Extract feature dict from a collection of traces.

        Returns all-zero dict immediately for empty input.
        """
        if not traces:
            return {k: 0.0 for k in FINGERPRINT_FEATURES}

        features: Dict[str, float] = {}
        features.update(self._decomposition_features(traces))
        features.update(self._decision_features(traces))
        features.update(self._tool_features(traces))
        features.update(self._uncertainty_features(traces))
        features.update(self._backtrack_features(traces))
        features.update(self._output_features(traces))
        return features

    # ── Decomposition ──────────────────────────────────────────────────────

    def _decomposition_features(self, traces: List[CognitiveTrace]) -> Dict[str, float]:
        depths: List[int] = []
        breadths: List[int] = []
        recursive_count = 0
        nodes_with_decomp = 0

        for trace in traces:
            d = trace.decomposition
            if d is None:
                continue
            nodes_with_decomp += 1
            depths.append(d.depth)
            breadths.append(len(d.subtasks))
            if d.depth > 0:
                recursive_count += 1

        n = len(depths)
        return {
            "decomposition_depth_mean": _safe_div(sum(depths), n),
            "decomposition_breadth_mean": _safe_div(sum(breadths), n),
            "decomposition_recursion_rate": _safe_div(recursive_count, nodes_with_decomp),
        }

    # ── Decision-making ────────────────────────────────────────────────────

    def _decision_features(self, traces: List[CognitiveTrace]) -> Dict[str, float]:
        all_nodes = [n for t in traces for n in t.decision_nodes]
        total = len(all_nodes)

        if total == 0:
            return {
                "decision_options_considered_mean": 0.0,
                "decision_confidence_mean": 0.0,
                "decision_confidence_variance": 0.0,
            }

        options_counts = [len(n.options_considered) for n in all_nodes]
        confidences = [n.confidence for n in all_nodes]
        mean_conf = _safe_div(sum(confidences), total)

        # Population variance
        variance = _safe_div(
            sum((c - mean_conf) ** 2 for c in confidences),
            total,
        )

        return {
            "decision_options_considered_mean": _safe_div(sum(options_counts), total),
            "decision_confidence_mean": mean_conf,
            "decision_confidence_variance": variance,
        }

    # ── Tool behavior ──────────────────────────────────────────────────────

    def _tool_features(self, traces: List[CognitiveTrace]) -> Dict[str, float]:
        all_tools = [e for t in traces for e in t.tool_selections]
        total = len(all_tools)

        if total == 0:
            return {
                "tool_selection_exploratory_rate": 0.0,
                "tool_selection_fallback_rate": 0.0,
                "tool_chaining_rate": 0.0,
                "tool_variety_index": 0.0,
            }

        exploratory = sum(1 for e in all_tools if e.reason == ToolSelectionReason.EXPLORATORY)
        fallback = sum(1 for e in all_tools if e.reason == ToolSelectionReason.FALLBACK)
        chained = sum(1 for e in all_tools if e.reason == ToolSelectionReason.CHAINED)
        unique_tools = len({e.tool_name for e in all_tools})

        return {
            "tool_selection_exploratory_rate": _safe_div(exploratory, total),
            "tool_selection_fallback_rate": _safe_div(fallback, total),
            "tool_chaining_rate": _safe_div(chained, total),
            "tool_variety_index": _safe_div(unique_tools, total),
        }

    # ── Uncertainty handling ───────────────────────────────────────────────

    def _uncertainty_features(self, traces: List[CognitiveTrace]) -> Dict[str, float]:
        all_uncertainty = [u for t in traces for u in t.uncertainty_expressions]
        total_uncertainty = len(all_uncertainty)
        total_decisions = sum(len(t.decision_nodes) for t in traces)

        resolved = sum(1 for u in all_uncertainty if u.resolved)
        scope_count = sum(1 for u in all_uncertainty if u.uncertainty_type == UncertaintyType.SCOPE)
        factual_count = sum(1 for u in all_uncertainty if u.uncertainty_type == UncertaintyType.FACTUAL)
        strategic_count = sum(1 for u in all_uncertainty if u.uncertainty_type == UncertaintyType.STRATEGIC)

        return {
            "uncertainty_expression_rate": _safe_div(total_uncertainty, max(total_decisions, len(traces))),
            "uncertainty_resolution_rate": _safe_div(resolved, total_uncertainty),
            "uncertainty_type_distribution": _safe_div(scope_count, total_uncertainty),
            "uncertainty_factual_rate": _safe_div(factual_count, total_uncertainty),
            "uncertainty_strategic_rate": _safe_div(strategic_count, total_uncertainty),
        }

    # ── Backtracking ───────────────────────────────────────────────────────

    def _backtrack_features(self, traces: List[CognitiveTrace]) -> Dict[str, float]:
        all_backtracks = [b for t in traces for b in t.backtracks]
        total_backtracks = len(all_backtracks)
        total_decisions = sum(len(t.decision_nodes) for t in traces)

        return {
            "backtrack_rate": _safe_div(total_backtracks, max(total_decisions, len(traces))),
            # Proxy: normalized backtrack count per trace (depth proxy without tree structure)
            "backtrack_depth": _safe_div(total_backtracks, len(traces)),
        }

    # ── Output patterns ────────────────────────────────────────────────────

    def _output_features(self, traces: List[CognitiveTrace]) -> Dict[str, float]:
        successes = sum(1 for t in traces if t.final_outcome == "success")
        durations = [t.duration_seconds for t in traces]
        output_lengths = [len(t.raw_output) for t in traces]
        n = len(traces)

        return {
            "task_success_rate": _safe_div(successes, n),
            "avg_duration_seconds": _safe_div(sum(durations), n),
            "output_verbosity": _safe_div(sum(output_lengths), n),
        }
