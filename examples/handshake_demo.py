"""
Demo: Full Semantic Handshake between Canza payment agents.
Run with: python examples/handshake_demo.py

Uses template-based SketchGenerator (no ANTHROPIC_API_KEY required).
"""
import tempfile
import os

from cfp.fingerprint.fingerprint import FingerprintComputer
from cfp.registry.store import FingerprintStore
from cfp.handshake.sketch import SketchGenerator
from cfp.handshake.protocol import SemanticHandshake
from cfp.utils.canza_fixtures import (
    make_router_traces,
    make_compliance_traces,
    make_fx_pricer_traces,
)

db_path = tempfile.mktemp(suffix=".db")
store = FingerprintStore(db_path)
embedder = store.get_embedder()
computer = FingerprintComputer(embedder=embedder)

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

sketch_gen = SketchGenerator()
handshake = SemanticHandshake(embedder=embedder, sketch_generator=sketch_gen)

problem = "Process a $50,000 USD→NGN remittance with enhanced compliance screening"

print("=" * 65)
print("SEMANTIC HANDSHAKE: payment-router ↔ compliance-checker")
print("=" * 65)
result_1 = handshake.handshake(fp_router, fp_compliance, problem)
print(f"Compatible:  {result_1.compatible}")
print(f"Score:       {result_1.compatibility_score:.4f}")
print(f"Decision:    {result_1.decision_reason}")
print(f"Duration:    {result_1.duration_seconds*1000:.1f}ms")
print()
print(f"Router sketch:     {result_1.sketch_a.approach_summary[:120]}...")
print(f"Compliance sketch: {result_1.sketch_b.approach_summary[:120]}...")

print()
print("=" * 65)
print("SEMANTIC HANDSHAKE: payment-router ↔ fx-pricer")
print("=" * 65)
result_2 = handshake.handshake(fp_router, fp_fx, "Price and route a USD→GHS corridor payment")
print(f"Compatible:  {result_2.compatible}")
print(f"Score:       {result_2.compatibility_score:.4f}")
print(f"Decision:    {result_2.decision_reason}")

store.close()
os.unlink(db_path)
