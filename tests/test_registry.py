"""Tests for FingerprintStore and FingerprintQuery."""
import os
import tempfile
import time
import pytest

from cfp.fingerprint.fingerprint import ConstitutionalFingerprint, FingerprintComputer
from cfp.fingerprint.embedder import LSHEmbedder, FEATURE_ORDER
from cfp.registry.store import FingerprintStore, FingerprintSchemaError
from cfp.registry.query import FingerprintQuery
from cfp.utils.canza_fixtures import make_router_traces, make_compliance_traces, make_fx_pricer_traces


@pytest.fixture
def tmp_store(tmp_path):
    db = str(tmp_path / "test.db")
    store = FingerprintStore(db)
    yield store
    store.close()


def make_fp(agent_id: str, embedding=None, features=None, notes=""):
    return ConstitutionalFingerprint(
        agent_id=agent_id,
        computed_at=time.time(),
        trace_count=3,
        features=features or {k: 0.0 for k in FEATURE_ORDER},
        embedding=embedding or [0.0] * 128,
        notes=notes,
    )


# ── FingerprintStore ──────────────────────────────────────────────────────

def test_save_and_get(tmp_store):
    fp = make_fp("agent-a")
    tmp_store.save(fp)
    got = tmp_store.get("agent-a")
    assert got is not None
    assert got.agent_id == "agent-a"
    assert got.trace_count == 3


def test_get_nonexistent_returns_none(tmp_store):
    assert tmp_store.get("nonexistent") is None


def test_save_upsert(tmp_store):
    fp1 = make_fp("agent-a")
    fp2 = ConstitutionalFingerprint(
        agent_id="agent-a", computed_at=time.time(), trace_count=10,
        features={k: 0.0 for k in FEATURE_ORDER}, embedding=[1.0] * 128,
    )
    tmp_store.save(fp1)
    tmp_store.save(fp2)
    got = tmp_store.get("agent-a")
    assert got.trace_count == 10  # updated


def test_list_agents(tmp_store):
    assert tmp_store.list_agents() == []
    tmp_store.save(make_fp("agent-b"))
    tmp_store.save(make_fp("agent-a"))
    agents = tmp_store.list_agents()
    assert "agent-a" in agents
    assert "agent-b" in agents


def test_delete(tmp_store):
    tmp_store.save(make_fp("agent-x"))
    assert tmp_store.delete("agent-x") is True
    assert tmp_store.get("agent-x") is None


def test_delete_nonexistent_returns_false(tmp_store):
    assert tmp_store.delete("nobody") is False


def test_all_embeddings(tmp_store):
    tmp_store.save(make_fp("agent-1", embedding=[0.0] * 128))
    tmp_store.save(make_fp("agent-2", embedding=[1.0] * 128))
    all_emb = tmp_store.all_embeddings()
    assert set(all_emb.keys()) == {"agent-1", "agent-2"}
    assert all_emb["agent-2"] == [1.0] * 128


def test_hyperplane_stability_across_sessions(tmp_path):
    """Hyperplane matrix loaded from DB must be identical to the one saved on first open."""
    db = str(tmp_path / "stable.db")
    store1 = FingerprintStore(db)
    matrix1 = store1.get_embedder().get_matrix()
    store1.close()

    store2 = FingerprintStore(db)
    matrix2 = store2.get_embedder().get_matrix()
    store2.close()

    assert matrix1 == matrix2, "Hyperplane matrix must be stable across sessions"


def test_notes_roundtrip(tmp_store):
    fp = make_fp("noted-agent", notes="tools:foo,bar;version:2")
    tmp_store.save(fp)
    got = tmp_store.get("noted-agent")
    assert got.notes == "tools:foo,bar;version:2"


# ── FingerprintQuery ──────────────────────────────────────────────────────

@pytest.fixture
def populated_store(tmp_path):
    db = str(tmp_path / "query.db")
    store = FingerprintStore(db)
    embedder = store.get_embedder()
    comp = FingerprintComputer(embedder=embedder)

    fp_r = comp.compute("router", make_router_traces(), notes="tools:corridor-lookup,rate-fetch,balance-check")
    fp_c = comp.compute("compliance", make_compliance_traces(), notes="tools:aml-check,kyc-lookup,sanctions-scan,rule-engine")
    fp_f = comp.compute("fx", make_fx_pricer_traces(), notes="tools:fx-rate-api,spread-calculator")

    for fp in [fp_r, fp_c, fp_f]:
        store.save(fp)

    query = FingerprintQuery(store, embedder)
    yield store, query, fp_r, fp_c, fp_f
    store.close()


def test_find_similar_returns_sorted_by_score(populated_store):
    store, query, fp_r, fp_c, fp_f = populated_store
    results = query.find_similar(fp_r, top_k=2)
    assert len(results) == 2
    assert results[0][1] >= results[1][1], "Results must be sorted by similarity desc"


def test_find_similar_excludes_self(populated_store):
    store, query, fp_r, fp_c, fp_f = populated_store
    results = query.find_similar(fp_r, top_k=5)
    agent_ids = [r[0] for r in results]
    assert "router" not in agent_ids


def test_find_similar_fx_ranks_above_compliance_for_router(populated_store):
    """FX pricer should rank as most similar to payment router."""
    store, query, fp_r, fp_c, fp_f = populated_store
    results = query.find_similar(fp_r, top_k=2)
    top_agent = results[0][0]
    assert top_agent == "fx", f"Expected fx as most similar to router, got {top_agent}"


def test_find_similar_min_similarity_filter(populated_store):
    store, query, fp_r, fp_c, fp_f = populated_store
    results = query.find_similar(fp_r, top_k=5, min_similarity=0.99)
    assert all(score >= 0.99 for _, score in results)


def test_find_similar_top_k_zero(populated_store):
    store, query, fp_r, fp_c, fp_f = populated_store
    assert query.find_similar(fp_r, top_k=0) == []


def test_find_complementary_compliance_ranks_first_for_fx(populated_store):
    """Compliance checker should be most complementary to FX pricer."""
    store, query, fp_r, fp_c, fp_f = populated_store
    results = query.find_complementary(fp_f, top_k=2)
    top_agent = results[0][0]
    assert top_agent == "compliance", (
        f"Expected compliance as most complementary to fx, got {top_agent}"
    )


def test_find_complementary_scores_inverted(populated_store):
    store, query, fp_r, fp_c, fp_f = populated_store
    similar = query.find_similar(fp_f, top_k=2)
    complementary = query.find_complementary(fp_f, top_k=2)

    # Most similar → least complementary
    most_similar = similar[0][0]
    least_complementary = complementary[-1][0]
    assert most_similar == least_complementary


def test_find_similar_empty_store(tmp_path):
    db = str(tmp_path / "empty.db")
    store = FingerprintStore(db)
    query = FingerprintQuery(store)
    fp = make_fp("query-agent")
    results = query.find_similar(fp, top_k=5)
    assert results == []
    store.close()


def test_schema_version_stored_on_first_open(tmp_path):
    """n_features is persisted when a new registry is created."""
    import sqlite3
    from cfp.fingerprint.embedder import FEATURE_ORDER
    db = str(tmp_path / "versioned.db")
    store = FingerprintStore(db)
    store.close()
    conn = sqlite3.connect(db)
    row = conn.execute("SELECT n_features FROM lsh_hyperplanes WHERE id = 1").fetchone()
    conn.close()
    assert row is not None
    assert row[0] == len(FEATURE_ORDER)


def test_schema_mismatch_raises(tmp_path):
    """Opening a DB built with a different feature count raises FingerprintSchemaError."""
    import sqlite3
    from cfp.fingerprint.embedder import FEATURE_ORDER
    db = str(tmp_path / "old.db")
    # Create a valid registry, then corrupt n_features to simulate old DB
    store = FingerprintStore(db)
    store.close()
    conn = sqlite3.connect(db)
    wrong_count = len(FEATURE_ORDER) + 5
    conn.execute("UPDATE lsh_hyperplanes SET n_features = ? WHERE id = 1", (wrong_count,))
    conn.commit()
    conn.close()
    with pytest.raises(FingerprintSchemaError, match="features"):
        FingerprintStore(db)
