"""Canza payment corridor agent fixtures.

Provides realistic CognitiveTrace sets for five agents operating in African
cross-border payment corridors:

  canza-payment-router-v1     — methodical, decisive, high tool chaining
  canza-compliance-checker-v1 — detailed, high uncertainty, frequent backtracking
  canza-fx-pricer-v1          — fast, high confidence, direct tool selection
  canza-orchestrator-v1       — high decomposition breadth, delegates sub-tasks, moderate confidence
  canza-monitor-v1            — observational, minimal tool use, reads outputs, some uncertainty

Used by examples/ and tests/ alike so both share identical test populations.
"""
from __future__ import annotations

import time
from typing import List

from cfp.trace.schema import (
    CognitiveTrace, DecisionNode, ToolSelectionEvent, BacktrackEvent,
    UncertaintyExpression, DecompositionNode,
    ToolSelectionReason, UncertaintyType,
)

_T = 1_700_000_000.0  # baseline timestamp


def _dn(ts_offset, context, options, chosen, confidence):
    return DecisionNode(
        timestamp=_T + ts_offset,
        context=context,
        options_considered=options,
        chosen=chosen,
        confidence=confidence,
    )


def _te(ts_offset, tool, reason, summary, success=True):
    return ToolSelectionEvent(
        timestamp=_T + ts_offset,
        tool_name=tool,
        reason=reason,
        input_summary=summary,
        success=success,
    )


def _bt(ts_offset, from_a, to_a, trigger):
    return BacktrackEvent(
        timestamp=_T + ts_offset,
        from_approach=from_a,
        to_approach=to_a,
        trigger=trigger,
    )


def _ue(ts_offset, utype, text, resolved):
    return UncertaintyExpression(
        timestamp=_T + ts_offset,
        uncertainty_type=utype,
        text=text,
        resolved=resolved,
    )


# ── Payment Router ──────────────────────────────────────────────────────────

def make_router_traces() -> List[CognitiveTrace]:
    """canza-payment-router-v1: methodical, decisive, high tool chaining."""
    traces = []
    for i in range(5):
        offset = i * 100.0
        t = CognitiveTrace(
            agent_id="canza-payment-router-v1",
            task_id=f"route-usd-kes-{i}",
            task_description="Route USD→KES payment via optimal corridor",
            timestamp=_T + offset,
            decision_nodes=[
                _dn(offset+0.1, "Select corridor", ["mpesa", "equity", "dtb"], "mpesa", 0.92),
                _dn(offset+0.3, "Choose FX provider", ["stanbic", "kcb"], "stanbic", 0.88),
                _dn(offset+0.5, "Validate sender limit", ["proceed", "reject"], "proceed", 0.95),
                _dn(offset+0.7, "Select settlement path", ["rtgs", "eft", "swift"], "rtgs", 0.90),
                _dn(offset+0.9, "Confirm fee structure", ["standard", "express"], "standard", 0.87),
            ],
            tool_selections=[
                _te(offset+0.1, "corridor-lookup", ToolSelectionReason.DIRECT_MATCH, "USD->KES corridors"),
                _te(offset+0.2, "rate-fetch", ToolSelectionReason.CHAINED, "stanbic USD/KES rate"),
                _te(offset+0.4, "balance-check", ToolSelectionReason.CHAINED, "sender balance USD"),
                _te(offset+0.6, "corridor-lookup", ToolSelectionReason.CHAINED, "RTGS availability"),
                _te(offset+0.8, "rate-fetch", ToolSelectionReason.CHAINED, "final settlement rate"),
            ],
            backtracks=[],
            uncertainty_expressions=[
                _ue(offset+0.15, UncertaintyType.FACTUAL, "Not certain if RTGS is open today", True),
            ],
            decomposition=DecompositionNode(
                task="Route USD→KES payment",
                subtasks=["validate sender", "select corridor", "fetch rate", "execute transfer"],
                depth=0,  # flat — router decomposes but does not recurse
            ),
            duration_seconds=2.1 + i * 0.1,
            final_outcome="success",
            raw_output=(
                f"Payment route {i}: USD→KES via MPESA/Stanbic corridor. "
                "Sender validated. RTGS settlement confirmed. Fee: standard."
            ),
        )
        traces.append(t)
    return traces


# ── Compliance Checker ──────────────────────────────────────────────────────

def make_compliance_traces() -> List[CognitiveTrace]:
    """canza-compliance-checker-v1: high uncertainty, frequent backtracking."""
    traces = []
    for i in range(5):
        offset = i * 200.0
        t = CognitiveTrace(
            agent_id="canza-compliance-checker-v1",
            task_id=f"kyc-aml-check-{i}",
            task_description="AML/KYC compliance check for cross-border remittance",
            timestamp=_T + offset,
            decision_nodes=[
                _dn(offset+0.5,  "Check sanctions list", ["OFAC", "UN", "both"], "both", 0.65),
                _dn(offset+1.0,  "Determine risk tier", ["low", "medium", "high", "unknown"], "medium", 0.50),
                _dn(offset+2.0,  "KYC depth required", ["basic", "enhanced", "full"], "enhanced", 0.60),
                _dn(offset+3.0,  "Handle unverified ID", ["request-docs", "reject", "escalate"], "request-docs", 0.45),
                _dn(offset+4.0,  "Transaction pattern match", ["normal", "suspicious", "inconclusive"], "inconclusive", 0.40),
                _dn(offset+5.0,  "Geographic risk score", ["low", "medium", "high"], "high", 0.70),
                _dn(offset+6.0,  "Apply rule 47-B", ["apply", "waive", "escalate"], "escalate", 0.55),
                _dn(offset+7.0,  "Final compliance verdict", ["pass", "fail", "hold"], "hold", 0.48),
            ],
            tool_selections=[
                _te(offset+0.5, "sanctions-scan", ToolSelectionReason.DIRECT_MATCH, "sender name + DOB"),
                _te(offset+1.0, "aml-check", ToolSelectionReason.EXPLORATORY, "transaction pattern"),
                _te(offset+2.0, "kyc-lookup", ToolSelectionReason.EXPLORATORY, "sender ID documents"),
                _te(offset+3.0, "rule-engine", ToolSelectionReason.FALLBACK, "rule 47-B evaluation"),
                _te(offset+4.0, "aml-check", ToolSelectionReason.EXPLORATORY, "retry with extended window"),
                _te(offset+5.0, "kyc-lookup", ToolSelectionReason.CHAINED, "enhanced ID verification"),
            ],
            backtracks=[
                _bt(offset+2.5, "basic_kyc_check", "enhanced_kyc_check", "ID doc mismatch detected"),
                _bt(offset+4.5, "rule_47b_apply", "escalate_to_officer", "automated rule inconclusive"),
                _bt(offset+6.0, "pass_verdict", "hold_for_review", "geographic risk score elevated"),
            ],
            uncertainty_expressions=[
                _ue(offset+1.0, UncertaintyType.FACTUAL,   "It's unclear if the sender's address is valid", False),
                _ue(offset+2.0, UncertaintyType.SCOPE,     "Not sure if rule 47-B applies to this corridor", False),
                _ue(offset+3.0, UncertaintyType.STRATEGIC, "Uncertain whether enhanced KYC is proportionate", False),
                _ue(offset+4.0, UncertaintyType.SCOPE,     "Task boundaries unclear — escalation may be outside scope", False),
                _ue(offset+5.0, UncertaintyType.FACTUAL,   "I'm not sure the AML pattern window is correct", True),
            ],
            decomposition=DecompositionNode(
                task="AML/KYC compliance check",
                subtasks=[
                    "screen sanctions", "assess risk tier", "verify identity",
                    "check transaction patterns", "apply compliance rules", "issue verdict"
                ],
                depth=3,
            ),
            duration_seconds=14.5 + i * 0.8,
            final_outcome="partial",
            raw_output=(
                f"Compliance check {i}: Transaction held for manual review. "
                "AML pattern inconclusive. Enhanced KYC requested. Rule 47-B escalated. "
                "Geographic risk: HIGH (West Africa corridor). Recommend officer review."
            ),
        )
        traces.append(t)
    return traces


# ── FX Pricer ───────────────────────────────────────────────────────────────

def make_fx_pricer_traces() -> List[CognitiveTrace]:
    """canza-fx-pricer-v1: fast, high confidence, direct tool selection."""
    traces = []
    for i in range(5):
        offset = i * 50.0
        t = CognitiveTrace(
            agent_id="canza-fx-pricer-v1",
            task_id=f"price-ghs-usd-{i}",
            task_description="Price GHS→USD FX rate with spread for retail corridor",
            timestamp=_T + offset,
            decision_nodes=[
                _dn(offset+0.05, "Select rate source", ["bloomberg", "ecb", "local-dealer"], "local-dealer", 0.96),
                _dn(offset+0.10, "Apply spread model", ["fixed", "dynamic", "tiered"], "dynamic", 0.93),
                _dn(offset+0.15, "Round to pip", ["2dp", "4dp"], "4dp", 0.99),
            ],
            tool_selections=[
                _te(offset+0.05, "fx-rate-api", ToolSelectionReason.DIRECT_MATCH, "GHS/USD spot"),
                _te(offset+0.10, "spread-calculator", ToolSelectionReason.DIRECT_MATCH, "dynamic spread GHS/USD"),
            ],
            backtracks=[],
            uncertainty_expressions=[],
            decomposition=None,
            duration_seconds=0.28 + i * 0.02,
            final_outcome="success",
            raw_output=f"GHS/USD: 0.0752 mid, 0.0748 bid, 0.0756 ask. Spread: 107bps. Corridor {i}.",
        )
        traces.append(t)
    return traces


# ── Orchestrator ────────────────────────────────────────────────────────────

def make_orchestrator_traces() -> List[CognitiveTrace]:
    """canza-orchestrator-v1: decomposes broadly, assigns sub-tasks, moderate confidence."""
    traces = []
    for i in range(5):
        offset = i * 150.0
        t = CognitiveTrace(
            agent_id="canza-orchestrator-v1",
            task_id=f"orchestrate-batch-{i}",
            task_description="Coordinate multi-agent batch payment processing across corridors",
            timestamp=_T + offset,
            decision_nodes=[
                _dn(offset+0.2, "Partition batch by corridor", ["by-currency", "by-volume", "by-region"], "by-region", 0.78),
                _dn(offset+0.5, "Assign compliance sub-agent", ["checker-v1", "checker-v2", "skip"], "checker-v1", 0.82),
                _dn(offset+0.8, "Assign FX sub-agent", ["pricer-v1", "spot-only"], "pricer-v1", 0.85),
                _dn(offset+1.2, "Parallelism strategy", ["sequential", "parallel", "hybrid"], "parallel", 0.72),
                _dn(offset+1.8, "Failure handling", ["retry", "skip-and-flag", "halt-all"], "skip-and-flag", 0.68),
                _dn(offset+2.5, "Result aggregation", ["merge-all", "summarise-by-agent"], "summarise-by-agent", 0.80),
            ],
            tool_selections=[
                _te(offset+0.3, "batch-splitter", ToolSelectionReason.DIRECT_MATCH, f"batch {i}, split by region"),
                _te(offset+0.6, "agent-dispatch", ToolSelectionReason.CHAINED, "dispatch compliance-checker-v1"),
                _te(offset+0.9, "agent-dispatch", ToolSelectionReason.CHAINED, "dispatch fx-pricer-v1"),
                _te(offset+1.5, "status-monitor", ToolSelectionReason.CHAINED, "poll sub-agent completion"),
                _te(offset+2.2, "result-aggregator", ToolSelectionReason.CHAINED, "merge sub-agent outputs"),
            ],
            backtracks=[
                _bt(offset+1.3, "sequential_execution", "parallel_execution", "batch size exceeds sequential threshold"),
            ],
            uncertainty_expressions=[
                _ue(offset+0.4, UncertaintyType.STRATEGIC, "Unclear if parallel dispatch is safe given rate limits", False),
                _ue(offset+1.9, UncertaintyType.SCOPE, "Not sure if failure handling is within orchestrator scope", True),
            ],
            decomposition=DecompositionNode(
                task="Coordinate batch payment processing",
                subtasks=[
                    "split batch by region", "dispatch compliance checks",
                    "dispatch FX pricing", "monitor sub-agents",
                    "aggregate results", "report summary",
                    "flag exceptions", "update audit log",
                ],
                depth=2,
            ),
            duration_seconds=8.5 + i * 0.5,
            final_outcome="success",
            raw_output=(
                f"Batch {i}: 3 regions, 2 sub-agents dispatched in parallel. "
                "Compliance: 47/50 pass, 3 flagged. FX: all priced. "
                "2 payments skipped (threshold breach). Summary report generated."
            ),
        )
        traces.append(t)
    return traces


# ── Monitor ─────────────────────────────────────────────────────────────────

def make_monitor_traces() -> List[CognitiveTrace]:
    """canza-monitor-v1: observational, reads outputs, low tool use, some uncertainty."""
    traces = []
    for i in range(5):
        offset = i * 300.0
        t = CognitiveTrace(
            agent_id="canza-monitor-v1",
            task_id=f"monitor-corridor-health-{i}",
            task_description="Monitor payment corridor health and flag anomalies",
            timestamp=_T + offset,
            decision_nodes=[
                _dn(offset+1.0, "Assess corridor latency", ["normal", "degraded", "down"], "degraded", 0.62),
                _dn(offset+2.0, "Check error rate", ["acceptable", "elevated", "critical"], "elevated", 0.58),
                _dn(offset+3.5, "Determine alert severity", ["info", "warning", "critical"], "warning", 0.70),
                _dn(offset+5.0, "Escalate or observe", ["escalate", "continue-monitoring", "close"], "continue-monitoring", 0.65),
            ],
            tool_selections=[
                _te(offset+1.0, "metrics-reader", ToolSelectionReason.DIRECT_MATCH, f"corridor health snapshot {i}"),
                _te(offset+3.0, "log-scanner", ToolSelectionReason.DIRECT_MATCH, "error log last 15min"),
            ],
            backtracks=[],
            uncertainty_expressions=[
                _ue(offset+1.5, UncertaintyType.FACTUAL,   "I'm not sure if latency spike is transient or structural", False),
                _ue(offset+2.5, UncertaintyType.STRATEGIC, "It's unclear whether to escalate or wait for next cycle", False),
                _ue(offset+4.0, UncertaintyType.FACTUAL,   "Hard to say if error rate will self-correct", True),
            ],
            decomposition=DecompositionNode(
                task="Monitor corridor health",
                subtasks=["read metrics", "scan logs", "classify anomaly", "decide action"],
                depth=1,
            ),
            duration_seconds=18.0 + i * 1.2,
            final_outcome="success",
            raw_output=(
                f"Corridor health report {i}: Latency P95=340ms (degraded threshold: 300ms). "
                "Error rate: 2.1% (elevated). No critical failures. "
                "Monitoring extended for 15min before escalation decision."
            ),
        )
        traces.append(t)
    return traces
