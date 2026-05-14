import time
import pytest
from cfp.trace.schema import (
    CognitiveTrace, DecisionNode, ToolSelectionEvent, BacktrackEvent,
    UncertaintyExpression, DecompositionNode,
    ToolSelectionReason, UncertaintyType,
)
from cfp.trace.collector import ClaudeAdapter


def make_decision_node(ts=1.0, confidence=0.9, n_options=2):
    options = [f"option_{i}" for i in range(n_options)]
    return DecisionNode(
        timestamp=ts,
        context="Choose routing strategy",
        options_considered=options,
        chosen=options[0],
        confidence=confidence,
    )


def make_tool_event(ts=1.0, reason=ToolSelectionReason.DIRECT_MATCH, success=True):
    return ToolSelectionEvent(
        timestamp=ts,
        tool_name="corridor-lookup",
        reason=reason,
        input_summary="USD->KES corridor",
        success=success,
    )


def make_backtrack(ts=1.0):
    return BacktrackEvent(
        timestamp=ts,
        from_approach="try_mpesa_direct",
        to_approach="try_intermediary_bank",
        trigger="balance check failed",
    )


def make_uncertainty(ts=1.0, utype=UncertaintyType.FACTUAL, resolved=True):
    return UncertaintyExpression(
        timestamp=ts,
        uncertainty_type=utype,
        text="I'm not sure if the corridor is live",
        resolved=resolved,
    )


def make_decomposition(depth=0):
    return DecompositionNode(
        task="Route payment",
        subtasks=["validate sender", "check corridor", "execute transfer"],
        depth=depth,
    )


def make_trace(agent_id="agent-1", task_id="task-1"):
    return CognitiveTrace(
        agent_id=agent_id,
        task_id=task_id,
        task_description="Route USD->KES payment",
        timestamp=time.time(),
        decision_nodes=[make_decision_node(1.0), make_decision_node(2.0)],
        tool_selections=[
            make_tool_event(1.0, ToolSelectionReason.DIRECT_MATCH),
            make_tool_event(2.0, ToolSelectionReason.CHAINED),
        ],
        backtracks=[make_backtrack(3.0)],
        uncertainty_expressions=[make_uncertainty(1.5, UncertaintyType.FACTUAL, resolved=True)],
        decomposition=make_decomposition(0),
        duration_seconds=2.5,
        final_outcome="success",
        raw_output="Payment routed successfully via MPESA corridor.",
    )


# ── DecisionNode round-trip ────────────────────────────────────────────────

def test_decision_node_roundtrip():
    node = make_decision_node(confidence=0.85, n_options=3)
    restored = DecisionNode.from_dict(node.to_dict())
    assert restored.timestamp == node.timestamp
    assert restored.context == node.context
    assert restored.options_considered == node.options_considered
    assert restored.chosen == node.chosen
    assert restored.confidence == node.confidence


# ── ToolSelectionEvent round-trip ─────────────────────────────────────────

@pytest.mark.parametrize("reason", list(ToolSelectionReason))
def test_tool_selection_event_roundtrip(reason):
    event = make_tool_event(reason=reason)
    restored = ToolSelectionEvent.from_dict(event.to_dict())
    assert restored.tool_name == event.tool_name
    assert restored.reason == reason
    assert restored.success == event.success


# ── BacktrackEvent round-trip ─────────────────────────────────────────────

def test_backtrack_event_roundtrip():
    bt = make_backtrack()
    restored = BacktrackEvent.from_dict(bt.to_dict())
    assert restored.from_approach == bt.from_approach
    assert restored.to_approach == bt.to_approach
    assert restored.trigger == bt.trigger


# ── UncertaintyExpression round-trip ─────────────────────────────────────

@pytest.mark.parametrize("utype", list(UncertaintyType))
def test_uncertainty_expression_roundtrip(utype):
    expr = make_uncertainty(utype=utype, resolved=False)
    restored = UncertaintyExpression.from_dict(expr.to_dict())
    assert restored.uncertainty_type == utype
    assert restored.resolved is False


# ── DecompositionNode round-trip ─────────────────────────────────────────

def test_decomposition_node_roundtrip():
    node = make_decomposition(depth=2)
    restored = DecompositionNode.from_dict(node.to_dict())
    assert restored.task == node.task
    assert restored.subtasks == node.subtasks
    assert restored.depth == 2


# ── CognitiveTrace full round-trip ───────────────────────────────────────

def test_cognitive_trace_roundtrip():
    trace = make_trace()
    d = trace.to_dict()
    restored = CognitiveTrace.from_dict(d)

    assert restored.agent_id == trace.agent_id
    assert restored.task_id == trace.task_id
    assert restored.task_description == trace.task_description
    assert len(restored.decision_nodes) == 2
    assert len(restored.tool_selections) == 2
    assert restored.tool_selections[1].reason == ToolSelectionReason.CHAINED
    assert len(restored.backtracks) == 1
    assert len(restored.uncertainty_expressions) == 1
    assert restored.uncertainty_expressions[0].uncertainty_type == UncertaintyType.FACTUAL
    assert restored.decomposition is not None
    assert restored.decomposition.depth == 0
    assert restored.duration_seconds == 2.5
    assert restored.final_outcome == "success"
    assert restored.raw_output == trace.raw_output


def test_cognitive_trace_empty_lists_roundtrip():
    trace = CognitiveTrace(
        agent_id="bare-agent",
        task_id="bare-task",
        task_description="minimal trace",
        timestamp=0.0,
    )
    restored = CognitiveTrace.from_dict(trace.to_dict())
    assert restored.decision_nodes == []
    assert restored.tool_selections == []
    assert restored.backtracks == []
    assert restored.uncertainty_expressions == []
    assert restored.decomposition is None
    assert restored.final_outcome == ""


def test_cognitive_trace_null_fields_from_dict():
    """from_dict tolerates missing/null list fields."""
    data = {
        "agent_id": "a",
        "task_id": "t",
        "task_description": "desc",
        "timestamp": 0.0,
    }
    trace = CognitiveTrace.from_dict(data)
    assert trace.decision_nodes == []
    assert trace.decomposition is None


def test_all_tool_selection_reasons_serialize():
    for r in ToolSelectionReason:
        d = {"timestamp": 0.0, "tool_name": "t", "reason": r.value, "input_summary": "s", "success": True}
        ev = ToolSelectionEvent.from_dict(d)
        assert ev.reason == r


def test_all_uncertainty_types_serialize():
    for ut in UncertaintyType:
        d = {"timestamp": 0.0, "uncertainty_type": ut.value, "text": "x", "resolved": False}
        ue = UncertaintyExpression.from_dict(d)
        assert ue.uncertainty_type == ut


# ── ClaudeAdapter tests ───────────────────────────────────────────────────

def test_claude_adapter_simple_response_success():
    from tests.fixtures.claude_responses import SIMPLE_RESPONSE
    adapter = ClaudeAdapter()
    trace = adapter.parse_response(SIMPLE_RESPONSE, "agent-1", "task-1")
    assert trace.final_outcome == "success"
    assert trace.agent_id == "agent-1"
    assert len(trace.decision_nodes) >= 1


def test_claude_adapter_multi_tool_reasons():
    """Second and third tool calls to new tools are DIRECT_MATCH; repeated tool is FALLBACK."""
    from tests.fixtures.claude_responses import MULTI_TOOL_RESPONSE
    adapter = ClaudeAdapter()
    trace = adapter.parse_response(MULTI_TOOL_RESPONSE, "agent-2", "task-2")
    assert len(trace.tool_selections) == 3
    assert trace.tool_selections[0].reason == ToolSelectionReason.DIRECT_MATCH
    assert trace.tool_selections[1].reason == ToolSelectionReason.DIRECT_MATCH
    assert trace.tool_selections[2].reason == ToolSelectionReason.DIRECT_MATCH


def test_claude_adapter_repeated_tool_becomes_fallback():
    from tests.fixtures.claude_responses import FALLBACK_RESPONSE
    adapter = ClaudeAdapter()
    trace = adapter.parse_response(FALLBACK_RESPONSE, "agent-3", "task-3")
    tool_names = [t.tool_name for t in trace.tool_selections]
    assert tool_names.count("payment_status") == 2
    reasons = [t.reason for t in trace.tool_selections if t.tool_name == "payment_status"]
    assert reasons[0] == ToolSelectionReason.DIRECT_MATCH
    assert reasons[1] == ToolSelectionReason.FALLBACK


def test_claude_adapter_uncertain_thinking_yields_exploratory():
    from tests.fixtures.claude_responses import EXPLORATORY_RESPONSE
    adapter = ClaudeAdapter()
    trace = adapter.parse_response(EXPLORATORY_RESPONSE, "agent-4", "task-4")
    assert len(trace.tool_selections) == 1
    assert trace.tool_selections[0].reason == ToolSelectionReason.EXPLORATORY


def test_claude_adapter_confidence_lower_when_hedging():
    adapter = ClaudeAdapter()
    hedged = "I'm not sure which option is best. It might be A or it could be B. I'll try A."
    clear = "The best approach is A. I'll go with A."
    c_hedged = adapter._estimate_confidence(hedged)
    c_clear = adapter._estimate_confidence(clear)
    assert c_hedged < c_clear


def test_claude_adapter_multiple_decision_nodes_per_response():
    from tests.fixtures.claude_responses import MULTI_THINKING_RESPONSE
    adapter = ClaudeAdapter()
    trace = adapter.parse_response(MULTI_THINKING_RESPONSE, "agent-6", "task-6")
    assert len(trace.decision_nodes) >= 2


def test_claude_adapter_real_stop_reasons():
    from tests.fixtures.claude_responses import MULTI_TOOL_RESPONSE, SIMPLE_RESPONSE
    adapter = ClaudeAdapter()
    t_tool = adapter.parse_response(MULTI_TOOL_RESPONSE, "a", "t")
    assert t_tool.final_outcome == "partial"
    t_end = adapter.parse_response(SIMPLE_RESPONSE, "a", "t")
    assert t_end.final_outcome == "success"
