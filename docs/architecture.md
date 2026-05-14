# CFP V1 Architecture

## Overview

The Cognitive Fingerprint Protocol (CFP) treats agent reasoning style as a first-class addressable property. The core analogy is DNS: you resolve an agent not by name but by cognitive profile.

## Data flow

```
Agent task execution
       ↓
  CognitiveTrace   (cfp/trace/schema.py)
       ↓ ClaudeAdapter / ManualAdapter (cfp/trace/collector.py)
  [list of CognitiveTraces]
       ↓ FeatureExtractor (cfp/fingerprint/extractor.py)
  features: dict[str, float]   # 17 named features
       ↓ LSHEmbedder (cfp/fingerprint/embedder.py)
  embedding: list[float]       # 128-dim continuous SimHash
       ↓ FingerprintComputer (cfp/fingerprint/fingerprint.py)
  ConstitutionalFingerprint
       ↓ FingerprintStore (cfp/registry/store.py)
  SQLite registry
       ↓ FingerprintQuery (cfp/registry/query.py)
  similarity / complementary results
```

## LSH embedding

We use random hyperplane LSH with a continuous (SimHash) variant:

1. Extract 17 features → feature vector `v`
2. Normalize: `v_norm = tanh(v)` — maps rates [0,1] and unbounded means to a bounded range
3. Project: `p = H @ v_norm` where `H` is a 128×17 random Gaussian matrix (seed=42)
4. Embed: `e = tanh(p)` — continuous values in (-1,1)
5. Similarity: cosine similarity between two embeddings

The hyperplane matrix `H` is generated once per registry and persisted in the `lsh_hyperplanes` SQLite table. All agents in a registry share the same `H` — without this, cross-agent comparisons are meaningless.

## Semantic Handshake (waggle dance analogy)

The three-phase handshake maps to the honeybee waggle dance: bees communicate foraging direction before committing a swarm. Agents exchange compressed reasoning sketches (direction signals) before committing to collaboration.

**Phase 1 — Intention Declaration:** Agent A generates a ReasoningSketch describing its approach to the problem. This is contextual (problem-specific), unlike the fingerprint (constitutional/stable).

**Phase 2 — Approach Negotiation:** Agent B generates its own sketch. In V1, this is sequential; in V2+ it would be concurrent over the DHT.

**Phase 3 — Compatibility Decision:** Both agents independently compute a compatibility score. PROCEED requires both scores ≥ threshold (default 0.65). This is symmetric — neither agent can unilaterally proceed.

## Compatibility score formula

```
score = 0.6 × embedding_similarity
      + 0.2 × tool_coverage_score
      + 0.2 × uncertainty_alignment
```

- **embedding_similarity**: cosine similarity of the two fingerprint embeddings
- **tool_coverage_score**: `0.5 + 0.5 × jaccard(tools_a, tools_b)` — floor at 0.5 for pipeline agents with disjoint toolsets
- **uncertainty_alignment**: `1 - |unc_rate_a - unc_rate_b|` — agents with matched risk tolerance collaborate more predictably

## V2 roadmap (not in scope for V1)

- **Distributed C-DHT**: libp2p Kademlia with LSH key space so agents self-register and are discovered without a central registry
- **Isnad reasoning verification**: Merkle tree over reasoning traces, referencing the Islamic chain-of-transmission model — each reasoning step is cryptographically attested
- **Stigmergic reputation**: task outcome signals aggregate into a decentralized reputation layer
- **SentinelList**: peer discovery / exclusion list for known unreliable agents
