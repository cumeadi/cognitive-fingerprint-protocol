"""
Demo: Compute a fingerprint from manually constructed traces.
Run with: python examples/basic_fingerprint.py
"""
import time

from cfp.fingerprint.extractor import FeatureExtractor
from cfp.fingerprint.embedder import LSHEmbedder
from cfp.fingerprint.fingerprint import ConstitutionalFingerprint
from cfp.utils.canza_fixtures import make_router_traces

traces = make_router_traces()

extractor = FeatureExtractor()
embedder = LSHEmbedder(n_dimensions=128, seed=42)

features = extractor.extract(traces)
embedding = embedder.embed(features)

fingerprint = ConstitutionalFingerprint(
    agent_id="canza-payment-router-v1",
    computed_at=time.time(),
    trace_count=len(traces),
    features=features,
    embedding=embedding,
    notes="tools:corridor-lookup,rate-fetch,balance-check",
)

print(f"Fingerprint computed for {fingerprint.agent_id}")
print(f"  Traces used:       {fingerprint.trace_count}")
print(f"  Embedding dims:    {len(fingerprint.embedding)}")
print()
print("Key cognitive features:")
print(f"  decomp_depth_mean        = {features['decomposition_depth_mean']:.3f}")
print(f"  decision_confidence_mean = {features['decision_confidence_mean']:.3f}")
print(f"  tool_chaining_rate       = {features['tool_chaining_rate']:.3f}")
print(f"  uncertainty_rate         = {features['uncertainty_expression_rate']:.3f}")
print(f"  backtrack_rate           = {features['backtrack_rate']:.3f}")
print(f"  task_success_rate        = {features['task_success_rate']:.3f}")
print(f"  avg_duration_seconds     = {features['avg_duration_seconds']:.3f}")
