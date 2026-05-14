"""Tests for fingerprint extraction, LSH embedding, and ConstitutionalFingerprint."""
import time
import pytest
from cfp.fingerprint.extractor import FeatureExtractor, FINGERPRINT_FEATURES
from cfp.fingerprint.embedder import LSHEmbedder, FEATURE_ORDER
from cfp.fingerprint.fingerprint import ConstitutionalFingerprint, FingerprintComputer
from cfp.fingerprint.stability import FingerprintStabilityAnalyzer
from cfp.fingerprint.analysis import FeatureAnalyzer
from cfp.utils.canza_fixtures import make_router_traces, make_compliance_traces, make_fx_pricer_traces


# ── FeatureExtractor ──────────────────────────────────────────────────────

def test_feature_extraction_empty_traces():
    feats = FeatureExtractor().extract([])
    assert set(feats.keys()) == set(FINGERPRINT_FEATURES)
    assert all(v == 0.0 for v in feats.values())


def test_feature_extraction_returns_all_20_keys():
    traces = make_router_traces()
    feats = FeatureExtractor().extract(traces)
    assert len(feats) == 20
    assert set(feats.keys()) == set(FINGERPRINT_FEATURES)


def test_uncertainty_type_split_features_present():
    feats = FeatureExtractor().extract(make_compliance_traces())
    assert "uncertainty_factual_rate" in feats
    assert "uncertainty_strategic_rate" in feats
    assert "uncertainty_type_distribution" in feats
    total = feats["uncertainty_factual_rate"] + feats["uncertainty_strategic_rate"] + feats["uncertainty_type_distribution"]
    assert total <= 1.0 + 1e-9


def test_router_features_decisive_profile():
    feats = FeatureExtractor().extract(make_router_traces())
    assert feats["decision_confidence_mean"] > 0.85
    assert feats["tool_chaining_rate"] > 0.5
    assert feats["backtrack_rate"] == 0.0
    assert feats["task_success_rate"] == 1.0


def test_compliance_features_uncertain_profile():
    feats = FeatureExtractor().extract(make_compliance_traces())
    assert feats["backtrack_rate"] > 0.2
    assert feats["uncertainty_expression_rate"] > 0.3
    assert feats["decision_confidence_mean"] < 0.65
    assert feats["task_success_rate"] == 0.0  # all partial


def test_fx_features_fast_direct_profile():
    feats = FeatureExtractor().extract(make_fx_pricer_traces())
    assert feats["decision_confidence_mean"] > 0.9
    assert feats["backtrack_rate"] == 0.0
    assert feats["uncertainty_expression_rate"] == 0.0
    assert feats["avg_duration_seconds"] < 1.0


def test_division_by_zero_safety():
    """Single trace with no decisions/tools/etc. should not raise."""
    from cfp.trace.schema import CognitiveTrace
    trace = CognitiveTrace(
        agent_id="bare", task_id="t", task_description="d", timestamp=0.0
    )
    feats = FeatureExtractor().extract([trace])
    assert all(v == 0.0 or v >= 0.0 for v in feats.values())


# ── LSHEmbedder ───────────────────────────────────────────────────────────

def test_embedding_length():
    e = LSHEmbedder()
    emb = e.embed({k: 0.0 for k in FEATURE_ORDER})
    assert len(emb) == 128


def test_embedding_is_binary_by_default():
    e = LSHEmbedder(continuous=False)
    emb = e.embed({k: 0.5 for k in FEATURE_ORDER})
    assert all(v in (0.0, 1.0) for v in emb)


def test_embedding_is_continuous_when_requested():
    e = LSHEmbedder(continuous=True)
    emb = e.embed({k: 0.5 for k in FEATURE_ORDER})
    has_fractional = any(v not in (0.0, 1.0) for v in emb)
    assert has_fractional, "Continuous mode should produce non-binary values"


def test_self_similarity_is_one():
    e = LSHEmbedder(seed=42, continuous=True)
    feats = {k: 0.5 for k in FEATURE_ORDER}
    emb = e.embed(feats)
    assert abs(e.similarity(emb, emb) - 1.0) < 1e-9


def test_similarity_zero_vector_returns_zero():
    e = LSHEmbedder(continuous=True)
    emb = e.embed({k: 0.0 for k in FEATURE_ORDER})
    # Not all-zero in continuous mode, but test the guard directly
    assert e.similarity([0.0] * 128, [1.0] * 128) == 0.0
    assert e.similarity([1.0] * 128, [0.0] * 128) == 0.0


def test_from_matrix_produces_identical_embeddings():
    e1 = LSHEmbedder(seed=42)
    e2 = LSHEmbedder.from_matrix(e1.get_matrix())
    feats = {k: 0.7 for k in FEATURE_ORDER}
    assert e1.embed(feats) == e2.embed(feats)


def test_different_seeds_produce_different_matrices():
    e1 = LSHEmbedder(seed=42)
    e2 = LSHEmbedder(seed=99)
    feats = {k: 0.5 for k in FEATURE_ORDER}
    assert e1.embed(feats) != e2.embed(feats)


# ── Similarity ordering — the core CFP claim ─────────────────────────────

def test_router_fx_more_similar_than_router_compliance():
    """Payment router and FX pricer share decisive/confident style → more similar."""
    e = LSHEmbedder(seed=42, continuous=True)
    comp = FingerprintComputer(embedder=e)
    fp_r = comp.compute("router", make_router_traces())
    fp_f = comp.compute("fx", make_fx_pricer_traces())
    fp_c = comp.compute("compliance", make_compliance_traces())

    sim_rf = e.similarity(fp_r.embedding, fp_f.embedding)
    sim_rc = e.similarity(fp_r.embedding, fp_c.embedding)

    assert sim_rf > sim_rc, (
        f"Expected router-fx ({sim_rf:.4f}) > router-compliance ({sim_rc:.4f})"
    )


def test_router_fx_similarity_above_threshold():
    """Router and FX pricer should be meaningfully similar (> 0.60)."""
    e = LSHEmbedder(seed=42, continuous=True)
    comp = FingerprintComputer(embedder=e)
    fp_r = comp.compute("router", make_router_traces())
    fp_f = comp.compute("fx", make_fx_pricer_traces())
    sim = e.similarity(fp_r.embedding, fp_f.embedding)
    assert sim > 0.60, f"Router-FX similarity {sim:.4f} should be > 0.60"


def test_compliance_is_complementary_to_fx():
    """Compliance checker should be most complementary to FX pricer."""
    e = LSHEmbedder(seed=42, continuous=True)
    comp = FingerprintComputer(embedder=e)
    fp_r = comp.compute("router", make_router_traces())
    fp_f = comp.compute("fx", make_fx_pricer_traces())
    fp_c = comp.compute("compliance", make_compliance_traces())

    # Complementary = least similar
    sim_fc = e.similarity(fp_f.embedding, fp_c.embedding)
    sim_fr = e.similarity(fp_f.embedding, fp_r.embedding)

    assert sim_fc < sim_fr, (
        f"Compliance ({sim_fc:.4f}) should be less similar to FX than router ({sim_fr:.4f})"
    )


# ── ConstitutionalFingerprint ─────────────────────────────────────────────

def test_constitutional_fingerprint_roundtrip():
    fp = ConstitutionalFingerprint(
        agent_id="test-agent",
        computed_at=time.time(),
        trace_count=5,
        features={"a": 0.5, "b": 0.3},
        embedding=[0.0, 1.0, 0.0],
        version="cfp-1",
        notes="tools:foo,bar",
    )
    restored = ConstitutionalFingerprint.from_dict(fp.to_dict())
    assert restored.agent_id == fp.agent_id
    assert restored.features == fp.features
    assert restored.embedding == fp.embedding
    assert restored.version == fp.version
    assert restored.notes == fp.notes


def test_fingerprint_computer_produces_correct_shape():
    e = LSHEmbedder(seed=42)
    comp = FingerprintComputer(embedder=e)
    fp = comp.compute("canza-router", make_router_traces(), notes="tools:corridor-lookup")
    assert fp.agent_id == "canza-router"
    assert fp.trace_count == 5
    assert len(fp.embedding) == 128
    assert len(fp.features) == 20
    assert fp.version == "cfp-1"
    assert fp.notes == "tools:corridor-lookup"


# ── FingerprintStabilityAnalyzer ──────────────────────────────────────────

def test_stability_score_in_range():
    e = LSHEmbedder(seed=42, continuous=True)
    analyzer = FingerprintStabilityAnalyzer(e, n_bootstrap=10)
    report = analyzer.analyze("router", make_router_traces())
    assert 0.0 <= report.stability_score <= 1.0


def test_stability_feature_report_has_all_features():
    e = LSHEmbedder(seed=42, continuous=True)
    analyzer = FingerprintStabilityAnalyzer(e, n_bootstrap=10)
    report = analyzer.analyze("router", make_router_traces())
    assert set(report.feature_stability.keys()) == set(FINGERPRINT_FEATURES)


def test_stability_recommendation_thresholds():
    e = LSHEmbedder(seed=42, continuous=True)
    analyzer = FingerprintStabilityAnalyzer(e, n_bootstrap=10)
    report = analyzer.analyze("router", make_router_traces())
    assert report.recommendation in ("stable", "marginal", "insufficient")


def test_stability_more_traces_tends_higher_score():
    """A consistent set of traces should produce a stable or marginal report."""
    e = LSHEmbedder(seed=42, continuous=True)
    analyzer = FingerprintStabilityAnalyzer(e, n_bootstrap=10)
    traces = make_router_traces()
    report = analyzer.analyze("router", traces)
    # With 5 homogeneous traces, stability should be at least marginal
    assert report.stability_score >= 0.5


# ── FeatureAnalyzer ───────────────────────────────────────────────────────

@pytest.fixture
def three_fingerprints():
    e = LSHEmbedder(seed=42, continuous=True)
    comp = FingerprintComputer(embedder=e)
    fp_r = comp.compute("router", make_router_traces())
    fp_c = comp.compute("compliance", make_compliance_traces())
    fp_f = comp.compute("fx", make_fx_pricer_traces())
    return [fp_r, fp_c, fp_f]


def test_discriminative_power_returns_all_features(three_fingerprints):
    fa = FeatureAnalyzer()
    power = fa.discriminative_power(three_fingerprints)
    assert set(power.keys()) == set(FINGERPRINT_FEATURES)


def test_discriminative_power_values_non_negative(three_fingerprints):
    fa = FeatureAnalyzer()
    power = fa.discriminative_power(three_fingerprints)
    assert all(v >= 0.0 for v in power.values())


def test_redundancy_matrix_diagonal_is_one(three_fingerprints):
    fa = FeatureAnalyzer()
    matrix = fa.redundancy_matrix(three_fingerprints)
    for k in FINGERPRINT_FEATURES:
        assert abs(matrix[k][k] - 1.0) < 1e-6


def test_report_is_string(three_fingerprints):
    fa = FeatureAnalyzer()
    result = fa.report(three_fingerprints)
    assert isinstance(result, str)
    assert "discriminative" in result.lower()
