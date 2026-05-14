"""Tests for ReasoningSketch, SketchGenerator, SemanticHandshake, and HandshakeCalibrator."""
import time
import tempfile
import os
import pytest

from cfp.fingerprint.fingerprint import ConstitutionalFingerprint, FingerprintComputer
from cfp.fingerprint.embedder import LSHEmbedder, FEATURE_ORDER
from cfp.handshake.sketch import ReasoningSketch, SketchGenerator, _parse_tools_from_notes
from cfp.handshake.protocol import SemanticHandshake, HandshakeResult
from cfp.handshake.calibration import HandshakeCalibrator, OutcomeRecord, CalibrationResult
from cfp.registry.store import FingerprintStore
from cfp.utils.canza_fixtures import make_router_traces, make_compliance_traces, make_fx_pricer_traces


def make_fp(agent_id, features=None, embedding=None, notes=""):
    f = features or {k: 0.0 for k in FEATURE_ORDER}
    e = embedding or [0.5] * 128
    return ConstitutionalFingerprint(
        agent_id=agent_id, computed_at=time.time(), trace_count=5,
        features=f, embedding=e, notes=notes,
    )


# ── ReasoningSketch serialization ─────────────────────────────────────────

def test_reasoning_sketch_roundtrip():
    sketch = ReasoningSketch(
        agent_id="test",
        problem_context="route payment",
        approach_summary="direct problem-solving",
        key_assumptions=["data is available"],
        preferred_tools=["corridor-lookup"],
        uncertainty_flags=["corridor may be down"],
        estimated_steps=3,
        generated_at=time.time(),
    )
    restored = ReasoningSketch.from_dict(sketch.to_dict())
    assert restored.agent_id == sketch.agent_id
    assert restored.approach_summary == sketch.approach_summary
    assert restored.key_assumptions == sketch.key_assumptions
    assert restored.preferred_tools == sketch.preferred_tools
    assert restored.uncertainty_flags == sketch.uncertainty_flags
    assert restored.estimated_steps == sketch.estimated_steps


def test_reasoning_sketch_empty_lists_roundtrip():
    sketch = ReasoningSketch(
        agent_id="bare", problem_context="p", approach_summary="a",
        key_assumptions=[], preferred_tools=[], uncertainty_flags=[],
        estimated_steps=1, generated_at=0.0,
    )
    restored = ReasoningSketch.from_dict(sketch.to_dict())
    assert restored.key_assumptions == []
    assert restored.preferred_tools == []


# ── _parse_tools_from_notes ───────────────────────────────────────────────

def test_parse_tools_from_notes_basic():
    assert _parse_tools_from_notes("tools:foo,bar,baz") == ["foo", "bar", "baz"]


def test_parse_tools_from_notes_with_semicolon():
    assert _parse_tools_from_notes("tools:a,b;version:2") == ["a", "b"]


def test_parse_tools_from_notes_empty():
    assert _parse_tools_from_notes("") == []
    assert _parse_tools_from_notes("no-tools-prefix") == []


# ── SketchGenerator (template mode) ─────────────────────────────────────

def test_sketch_generator_produces_sketch():
    gen = SketchGenerator()
    fp = make_fp("router", notes="tools:corridor-lookup,rate-fetch")
    sketch = gen.generate(fp, "Route a payment")
    assert isinstance(sketch, ReasoningSketch)
    assert sketch.agent_id == "router"
    assert "Route a payment" in sketch.approach_summary
    assert sketch.estimated_steps >= 1
    assert sketch.generated_at > 0


def test_sketch_high_chaining_rate_reflected():
    gen = SketchGenerator()
    feats = {k: 0.0 for k in FEATURE_ORDER}
    feats["tool_chaining_rate"] = 0.8
    feats["decision_confidence_mean"] = 0.5
    fp = make_fp("chainer", features=feats)
    sketch = gen.generate(fp, "Use multiple tools")
    assert "chaining" in sketch.approach_summary.lower()


def test_sketch_high_backtrack_rate_reflected():
    gen = SketchGenerator()
    feats = {k: 0.0 for k in FEATURE_ORDER}
    feats["backtrack_rate"] = 0.5
    fp = make_fp("backtracker", features=feats)
    sketch = gen.generate(fp, "Iterative problem")
    assert "backtrack" in sketch.approach_summary.lower() or "iterative" in sketch.approach_summary.lower()


def test_sketch_high_uncertainty_populates_flags():
    gen = SketchGenerator()
    feats = {k: 0.0 for k in FEATURE_ORDER}
    feats["uncertainty_expression_rate"] = 0.6
    fp = make_fp("uncertain", features=feats)
    sketch = gen.generate(fp, "Ambiguous problem")
    assert len(sketch.uncertainty_flags) > 0


def test_sketch_preferred_tools_from_notes():
    gen = SketchGenerator()
    fp = make_fp("tooled", notes="tools:fx-rate-api,spread-calculator")
    sketch = gen.generate(fp, "Price FX")
    assert "fx-rate-api" in sketch.preferred_tools
    assert "spread-calculator" in sketch.preferred_tools


def test_sketch_no_tools_in_notes_gives_empty_list():
    gen = SketchGenerator()
    fp = make_fp("bare")
    sketch = gen.generate(fp, "Generic task")
    assert sketch.preferred_tools == []


def test_sketch_estimated_steps_at_least_one():
    gen = SketchGenerator()
    fp = make_fp("min-steps")  # all features zero
    sketch = gen.generate(fp, "Empty")
    assert sketch.estimated_steps >= 1


# ── SemanticHandshake ─────────────────────────────────────────────────────

@pytest.fixture
def handshake_setup(tmp_path):
    db = str(tmp_path / "hs.db")
    store = FingerprintStore(db)
    embedder = store.get_embedder()
    comp = FingerprintComputer(embedder=embedder)

    fp_r = comp.compute("router", make_router_traces(), notes="tools:corridor-lookup,rate-fetch,balance-check")
    fp_c = comp.compute("compliance", make_compliance_traces(), notes="tools:aml-check,kyc-lookup,sanctions-scan,rule-engine")
    fp_f = comp.compute("fx", make_fx_pricer_traces(), notes="tools:fx-rate-api,spread-calculator")

    gen = SketchGenerator()
    hs = SemanticHandshake(embedder=embedder, sketch_generator=gen)

    yield hs, fp_r, fp_c, fp_f, embedder
    store.close()


def test_handshake_router_fx_compatible(handshake_setup):
    """Payment router and FX pricer share decisive/confident style → PROCEED."""
    hs, fp_r, fp_c, fp_f, _ = handshake_setup
    result = hs.handshake(fp_r, fp_f, "Route and price a USD→GHS payment")
    assert isinstance(result, HandshakeResult)
    assert result.compatible is True, (
        f"Expected router+fx to be compatible, got score={result.compatibility_score:.4f}. "
        f"Decision: {result.decision_reason}"
    )


def test_handshake_router_compliance_incompatible(handshake_setup):
    """Payment router and compliance checker have mismatched styles → DECLINE."""
    hs, fp_r, fp_c, fp_f, _ = handshake_setup
    result = hs.handshake(fp_r, fp_c, "Compliance-gated payment routing")
    assert isinstance(result, HandshakeResult)
    assert result.compatible is False, (
        f"Expected router+compliance to be incompatible, got score={result.compatibility_score:.4f}. "
        f"Decision: {result.decision_reason}"
    )


def test_handshake_result_has_both_sketches(handshake_setup):
    hs, fp_r, fp_c, fp_f, _ = handshake_setup
    result = hs.handshake(fp_r, fp_f, "Test problem")
    assert result.sketch_a.agent_id == "router"
    assert result.sketch_b.agent_id == "fx"
    assert result.sketch_a.problem_context == "Test problem"


def test_handshake_result_score_in_range(handshake_setup):
    hs, fp_r, fp_c, fp_f, _ = handshake_setup
    result = hs.handshake(fp_r, fp_f, "Test")
    assert 0.0 <= result.compatibility_score <= 1.0


def test_handshake_result_has_decision_reason(handshake_setup):
    hs, fp_r, fp_c, fp_f, _ = handshake_setup
    result = hs.handshake(fp_r, fp_c, "Test")
    assert "PROCEED" in result.decision_reason or "DECLINE" in result.decision_reason
    assert "threshold=" in result.decision_reason


def test_handshake_result_serializes(handshake_setup):
    hs, fp_r, fp_c, fp_f, _ = handshake_setup
    result = hs.handshake(fp_r, fp_f, "Test")
    d = result.to_dict()
    assert d["agent_a_id"] == "router"
    assert d["agent_b_id"] == "fx"
    assert isinstance(d["compatible"], bool)
    assert "approach_summary" in d["sketch_a"]


def test_handshake_symmetry_of_compatibility_score(handshake_setup):
    """Handshake A↔B and B↔A should produce the same combined score."""
    hs, fp_r, fp_c, fp_f, _ = handshake_setup
    result_ab = hs.handshake(fp_r, fp_f, "Same problem")
    result_ba = hs.handshake(fp_f, fp_r, "Same problem")
    assert abs(result_ab.compatibility_score - result_ba.compatibility_score) < 0.01


def test_handshake_custom_threshold(handshake_setup):
    """Lowering threshold makes more pairs compatible."""
    hs, fp_r, fp_c, fp_f, embedder = handshake_setup
    gen = SketchGenerator()
    hs_low = SemanticHandshake(embedder=embedder, sketch_generator=gen, compatibility_threshold=0.3)
    result = hs_low.handshake(fp_r, fp_c, "Low bar problem")
    assert result.compatible is True


# ── HandshakeCalibrator ───────────────────────────────────────────────────

@pytest.fixture
def calibration_setup(tmp_path):
    db = str(tmp_path / "cal.db")
    store = FingerprintStore(db)
    embedder = store.get_embedder()
    comp = FingerprintComputer(embedder=embedder)

    fp_r = comp.compute("router", make_router_traces(), notes="tools:corridor-lookup,rate-fetch")
    fp_c = comp.compute("compliance", make_compliance_traces(), notes="tools:aml-check,kyc-lookup")
    fp_f = comp.compute("fx", make_fx_pricer_traces(), notes="tools:fx-rate-api,spread-calculator")

    gen = SketchGenerator()
    sk_r = gen.generate(fp_r, "Payment routing")
    sk_c = gen.generate(fp_c, "Compliance check")
    sk_f = gen.generate(fp_f, "FX pricing")

    # Ground truth: router+fx compatible, router+compliance not
    outcomes = [
        OutcomeRecord(fp_r, fp_f, sk_r, sk_f, actual_compatible=True),
        OutcomeRecord(fp_r, fp_c, sk_r, sk_c, actual_compatible=False),
        OutcomeRecord(fp_f, fp_c, sk_f, sk_c, actual_compatible=False),
    ]

    calibrator = HandshakeCalibrator(embedder)
    yield calibrator, outcomes, embedder, fp_r, fp_c, fp_f

    store.close()


def test_calibration_returns_valid_weights(calibration_setup):
    calibrator, outcomes, *_ = calibration_setup
    result = calibrator.calibrate(outcomes, weight_grid_steps=5)
    w1, w2, w3 = result.weights
    assert abs(w1 + w2 + w3 - 1.0) < 1e-6
    assert all(0.0 <= w <= 1.0 for w in (w1, w2, w3))


def test_calibration_accuracy_in_range(calibration_setup):
    calibrator, outcomes, *_ = calibration_setup
    result = calibrator.calibrate(outcomes, weight_grid_steps=5)
    assert 0.0 <= result.accuracy <= 1.0


def test_calibration_with_known_outcomes(calibration_setup):
    calibrator, outcomes, *_ = calibration_setup
    result = calibrator.calibrate(outcomes, weight_grid_steps=5)
    assert result.n_samples == 3
    assert isinstance(result.threshold, float)


def test_handshake_accepts_calibrated_weights(calibration_setup):
    calibrator, outcomes, embedder, fp_r, fp_c, fp_f = calibration_setup
    result = calibrator.calibrate(outcomes, weight_grid_steps=5)
    gen = SketchGenerator()
    hs = SemanticHandshake(
        embedder=embedder,
        sketch_generator=gen,
        compatibility_threshold=result.threshold,
        weights=result.weights,
    )
    hr = hs.handshake(fp_r, fp_f, "Calibrated handshake")
    assert isinstance(hr, HandshakeResult)
    assert 0.0 <= hr.compatibility_score <= 1.0
