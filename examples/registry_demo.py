"""
Demo: Register 3 Canza agents, run similarity and complementary queries.
Run with: python examples/registry_demo.py
"""
import tempfile
import os

from cfp.fingerprint.fingerprint import FingerprintComputer
from cfp.registry.store import FingerprintStore
from cfp.registry.query import FingerprintQuery
from cfp.utils.canza_fixtures import (
    make_router_traces,
    make_compliance_traces,
    make_fx_pricer_traces,
)

# Use a temp DB so demo is self-contained
db_path = tempfile.mktemp(suffix=".db")

store = FingerprintStore(db_path)
embedder = store.get_embedder()
computer = FingerprintComputer(embedder=embedder)

print("=== Registering Canza agents ===")

fp_router = computer.compute(
    "canza-payment-router-v1",
    make_router_traces(),
    notes="tools:corridor-lookup,rate-fetch,balance-check",
)
fp_compliance = computer.compute(
    "canza-compliance-checker-v1",
    make_compliance_traces(),
    notes="tools:aml-check,kyc-lookup,sanctions-scan,rule-engine",
)
fp_fx = computer.compute(
    "canza-fx-pricer-v1",
    make_fx_pricer_traces(),
    notes="tools:fx-rate-api,spread-calculator",
)

for fp in [fp_router, fp_compliance, fp_fx]:
    store.save(fp)
    print(f"  Registered: {fp.agent_id} ({fp.trace_count} traces)")

print(f"\nRegistry contains: {store.list_agents()}")

# ── Similarity query ───────────────────────────────────────────────────────
query = FingerprintQuery(store, embedder)

print("\n=== Agents most similar to payment-router ===")
print("  (expected: fx-pricer ranks #1 — both decisive, confident, fast)")
for agent_id, score in query.find_similar(fp_router, top_k=3):
    print(f"  {agent_id:<40} similarity={score:.4f}")

print("\n=== Agents most similar to compliance-checker ===")
for agent_id, score in query.find_similar(fp_compliance, top_k=3):
    print(f"  {agent_id:<40} similarity={score:.4f}")

# ── Complementary query ────────────────────────────────────────────────────
print("\n=== Agents complementary to fx-pricer ===")
print("  (expected: compliance-checker ranks #1 — opposite reasoning styles)")
for agent_id, score in query.find_complementary(fp_fx, top_k=3):
    print(f"  {agent_id:<40} complementary_score={score:.4f}")

store.close()
os.unlink(db_path)
print("\nDone.")
