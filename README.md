# Cognitive Fingerprint Protocol (CFP)

**Agent discovery infrastructure that indexes AI agents by *how they reason*, not what capabilities they claim.**

CFP is an open-source Python library from [ParallelScore](https://parallelscore.io). It treats an agent's reasoning style — decomposition depth, confidence patterns, uncertainty handling, tool selection behavior, backtracking tendencies — as a stable, addressable property. The core analogy is DNS: instead of looking up an agent by name or function, you resolve it by cognitive profile.

> *Research by Chika Umeadi — ParallelScore / Parallel Holdings*

---

## Why this exists

Multi-agent systems today discover collaborators by capability label: "this agent does compliance", "that one does pricing". Labels don't tell you whether two agents will reason well together. A compliance agent that hedges constantly will clash with a payment router that expects decisive sub-outputs. A high-confidence orchestrator paired with a cautious monitor will misread each other's signals.

CFP gives agents a way to find each other by **style compatibility**, not just capability overlap — and to negotiate collaboration through a structured handshake before committing work.

---

## Install

```bash
git clone https://github.com/parallelscore/cfp
cd cfp
pip install -e ".[dev]"
```

Requires Python ≥ 3.9. Core runtime deps: `numpy`. The `anthropic` package is optional — only needed if you want live API-backed sketch generation in a future version.

---

## Quickstart

### 1. Compute a fingerprint

```bash
python examples/basic_fingerprint.py
```

```
Fingerprint computed for canza-payment-router-v1
  Traces used:       5
  Embedding dims:    128

Key cognitive features:
  decision_confidence_mean = 0.904
  tool_chaining_rate       = 0.800
  backtrack_rate           = 0.000
  task_success_rate        = 1.000
```

### 2. Register agents and run similarity search

```bash
python examples/registry_demo.py
```

```
=== Agents most similar to payment-router ===
  canza-fx-pricer-v1          similarity=0.6495   ← both decisive, confident
  canza-compliance-checker-v1 similarity=0.6221

=== Agents complementary to fx-pricer ===
  canza-compliance-checker-v1 complementary_score=0.5326  ← opposite styles
```

### 3. Run a Semantic Handshake

```bash
python examples/handshake_demo.py
```

```
SEMANTIC HANDSHAKE: payment-router ↔ fx-pricer
Compatible:  True
Score:       0.6497
Decision:    PROCEED: A→B score=0.650, B→A score=0.650 (threshold=0.64)

SEMANTIC HANDSHAKE: payment-router ↔ compliance-checker
Compatible:  False
Score:       0.5883
Decision:    DECLINE: A→B score=0.588, B→A score=0.588 (threshold=0.64)
```

### Run tests

```bash
pytest tests/ -v   # 92 tests, all pass in < 1 second
```

---

## Core concepts

### CognitiveTrace

The input unit. Captures a single agent task execution: what choices were weighed, what tools were selected and why, where the agent backtracked, how uncertainty was expressed, and how the task was decomposed.

```python
import cfp

trace = cfp.CognitiveTrace(
    agent_id="my-agent",
    task_id="task-001",
    task_description="Route payment",
    timestamp=time.time(),
    decision_nodes=[
        cfp.DecisionNode(
            timestamp=time.time(),
            context="Select corridor",
            options_considered=["mpesa", "equity"],
            chosen="mpesa",
            confidence=0.92,
        )
    ],
    tool_selections=[
        cfp.ToolSelectionEvent(
            timestamp=time.time(),
            tool_name="corridor-lookup",
            reason=cfp.ToolSelectionReason.DIRECT_MATCH,
            input_summary="USD->KES corridors",
            success=True,
        )
    ],
)
```

### ConstitutionalFingerprint

The output. A 128-dim continuous SimHash embedding plus a 20-feature dict capturing stable reasoning style. "Constitutional" because it describes how an agent reasons across tasks, not what it does on any one task.

```python
store = cfp.FingerprintStore("my_registry.db")
computer = cfp.FingerprintComputer(embedder=store.get_embedder())

fingerprint = computer.compute("my-agent", traces, notes="tools:tool1,tool2")
store.save(fingerprint)
```

The LSH hyperplane matrix is generated once per registry and persisted in SQLite. Always call `store.get_embedder()` — never instantiate `LSHEmbedder` directly for an existing registry, or cross-agent comparisons become meaningless.

### The 20 features

Each fingerprint encodes reasoning style across six domains:

| Domain | Features |
|--------|----------|
| Decomposition | `decomposition_depth_mean`, `decomposition_breadth_mean`, `decomposition_recursion_rate` |
| Decisions | `decision_options_considered_mean`, `decision_confidence_mean`, `decision_confidence_variance` |
| Tool use | `tool_selection_exploratory_rate`, `tool_selection_fallback_rate`, `tool_chaining_rate`, `tool_variety_index` |
| Uncertainty | `uncertainty_expression_rate`, `uncertainty_resolution_rate`, `uncertainty_type_distribution`, `uncertainty_factual_rate`, `uncertainty_strategic_rate` |
| Backtracking | `backtrack_rate`, `backtrack_depth` |
| Output | `task_success_rate`, `avg_duration_seconds`, `output_verbosity` |

### Semantic Handshake

Three-phase protocol inspired by the honeybee waggle dance — bees communicate foraging *direction* before committing a swarm. Agents exchange compressed reasoning sketches before committing to collaboration.

**Phase 1 — Intention Declaration:** Agent A generates a `ReasoningSketch` for the current problem.  
**Phase 2 — Approach Negotiation:** Agent B generates its own sketch.  
**Phase 3 — Compatibility Decision:** Both agents independently score compatibility. PROCEED requires both A→B *and* B→A scores ≥ threshold. Neither agent can unilaterally proceed.

```python
gen = cfp.SketchGenerator()   # template mode — no API key needed
hs = cfp.SemanticHandshake(embedder=store.get_embedder(), sketch_generator=gen)

result = hs.handshake(fingerprint_a, fingerprint_b, "Describe the problem here")
print(result.compatible, result.decision_reason)
```

Compatibility is scored as:

```
score = 0.6 × embedding_cosine_similarity
      + 0.2 × tool_coverage_score          # Jaccard with 0.5 floor for pipeline agents
      + 0.2 × uncertainty_alignment        # matched risk tolerance
```

Weights are configurable and can be calibrated from observed collaboration outcomes (see `HandshakeCalibrator`).

---

## Full API

All public classes are importable from the top-level `cfp` package.

### Collecting traces from real agents

**Claude API (extended thinking)**

```python
adapter = cfp.ClaudeAdapter()
trace = adapter.parse_response(
    response=claude_api_response_dict,
    agent_id="my-claude-agent",
    task_id="task-001",
)
```

The adapter detects backtrack language, hedging, and tool reason codes (DIRECT_MATCH / EXPLORATORY / FALLBACK / CHAINED) from extended thinking blocks. It extracts one `DecisionNode` per decision-bearing paragraph, with confidence estimated from hedging density.

**Manual (for testing and offline use)**

```python
adapter = cfp.ManualAdapter()
trace = adapter.from_dict({
    "agent_id": "my-agent",
    "task_id": "task-001",
    "task_description": "...",
    "timestamp": time.time(),
    "decision_nodes": [...],
    "tool_selections": [...],
})
```

### Registry queries

```python
query = cfp.FingerprintQuery(store)

# Nearest-neighbor by reasoning style
similar = query.find_similar(fingerprint, top_k=5, min_similarity=0.5)

# Opposite style — useful for complementary pairing
complementary = query.find_complementary(fingerprint, top_k=3)
```

### Fingerprint stability

Know whether you have enough traces before trusting a fingerprint:

```python
analyzer = cfp.FingerprintStabilityAnalyzer(store.get_embedder(), n_bootstrap=50)
report = analyzer.analyze("my-agent", traces)

print(report.stability_score)    # 0.0–1.0; mean pairwise cosine similarity across bootstrap samples
print(report.recommendation)     # "stable" | "marginal" | "insufficient"
print(report.feature_stability)  # per-feature coefficient of variation
```

### Feature analysis

Understand which features distinguish your agent population:

```python
fa = cfp.FeatureAnalyzer()

power = fa.discriminative_power([fp_a, fp_b, fp_c])  # inter-agent variance per feature
matrix = fa.redundancy_matrix([fp_a, fp_b, fp_c])    # Pearson correlation between features
print(fa.report([fp_a, fp_b, fp_c]))                 # human-readable summary
```

### Handshake weight calibration

Derive compatibility weights from observed collaboration outcomes rather than tuning by hand:

```python
outcomes = [
    cfp.OutcomeRecord(fp_a, fp_b, sketch_a, sketch_b, actual_compatible=True),
    cfp.OutcomeRecord(fp_a, fp_c, sketch_a, sketch_c, actual_compatible=False),
]

calibrator = cfp.HandshakeCalibrator(store.get_embedder())
result = calibrator.calibrate(outcomes)

hs = cfp.SemanticHandshake(
    embedder=store.get_embedder(),
    sketch_generator=gen,
    compatibility_threshold=result.threshold,
    weights=result.weights,
)
```

---

## Repository structure

```
cfp/
├── cfp/
│   ├── __init__.py            public API surface
│   ├── trace/                 schema.py, collector.py
│   ├── fingerprint/           extractor.py, embedder.py, fingerprint.py,
│   │                          stability.py, analysis.py
│   ├── registry/              store.py, query.py
│   ├── handshake/             sketch.py, protocol.py, calibration.py
│   └── utils/                 canza_fixtures.py
├── tests/                     92 tests
│   └── fixtures/              claude_responses.py (mock API shapes)
├── examples/                  basic_fingerprint.py, registry_demo.py,
│                              handshake_demo.py
└── docs/                      architecture.md
```

---

## Roadmap

### V1 — complete ✓
- Fingerprint pipeline: `CognitiveTrace` → 20 features → 128-dim continuous SimHash embedding
- SQLite registry with nearest-neighbor similarity and complementary search
- Semantic Handshake (three-phase, waggle dance analogy) with configurable weights
- Fingerprint stability analyzer (bootstrap resampling)
- Feature analysis utilities (discriminative power, redundancy matrix)
- Handshake weight calibration from observed outcomes
- `ClaudeAdapter` for extended thinking API responses
- Schema versioning: `FingerprintSchemaError` on feature-count mismatch

### V1.1 — near-term
- **ClaudeAdapter validation against real API responses.** The current adapter uses regex heuristics validated only against synthetic fixtures. Running against a sample of real Claude extended thinking responses is the prerequisite for any production use.
- **Fingerprint migration tooling.** Currently, adding features requires rebuilding every registry from scratch. A migration utility that recomputes embeddings in-place (same traces, new feature set) would make feature iteration much less disruptive.
- **Multi-model trace collection.** `OpenAIAdapter` and a generic `StructuredOutputAdapter` (for any model that can emit structured reasoning) to make CFP model-agnostic.
- **Fingerprint signing.** Each `ConstitutionalFingerprint` should carry a signature from the agent or system that computed it. Without this, any node can claim any cognitive profile — a prerequisite for distributed use.

### V2 — distributed infrastructure
- **C-DHT (Cognitive Distributed Hash Table).** libp2p Kademlia with an LSH key space so agents self-register and are discovered without a central registry. Agents with similar fingerprints naturally cluster in the same DHT region.
- **Concurrent Semantic Handshake.** V1 handshake is sequential (A then B). V2 would run both sketches concurrently over the DHT, collapsing latency for large agent networks.
- **SentinelList.** A peer discovery and exclusion list for agents with known unreliable reasoning patterns — the CFP equivalent of a DNS blocklist.

### V3 — trust and verification
- **Isnad reasoning verification.** A Merkle tree over reasoning traces, referencing the Islamic chain-of-transmission (*isnad*) model: each reasoning step is cryptographically attested by the agent that produced it, and the chain is verifiable by any observer. Makes fingerprints tamper-evident.
- **Stigmergic reputation.** Task outcome signals aggregate into a decentralized reputation layer — agents leave indirect signals in the environment (like ant pheromones) rather than requiring explicit peer review. High-performing reasoning styles become discoverable through accumulated outcome data.

---

## Areas of opportunity

CFP is early-stage and has well-defined open problems. Good places to contribute:

**Trace collection**
- Validate and harden `ClaudeAdapter` against real extended thinking API responses
- Build `OpenAIAdapter` for o1/o3-style reasoning traces
- Build a `StructuredOutputAdapter` that works with any model that can emit JSON reasoning steps

**Feature engineering**
- The current 20 features were designed from first principles. Empirical analysis on real agent populations may reveal better discriminators or redundant features worth pruning.
- Temporal features: how reasoning style *shifts* across a session, not just its average
- Task-conditional features: reasoning patterns conditioned on task category (planning vs. retrieval vs. synthesis)

**Embedding and search**
- Benchmark continuous SimHash against learned embeddings (e.g. a small MLP trained on collaboration outcomes) — does supervised embedding improve compatibility prediction?
- Approximate nearest-neighbor indexing (HNSW, FAISS) for registries with thousands of agents

**Calibration and evaluation**
- The handshake compatibility weights (0.6/0.2/0.2) have only been validated on a 5-agent synthetic population. A benchmark dataset of real agent pairs with observed collaboration outcomes would let the community evaluate and improve the formula.
- Multi-objective calibration: optimise for both accuracy and calibration confidence, not just accuracy

**Protocol extensions**
- Sketch generation powered by live model inference (the `SketchGenerator` is currently template-based)
- Asymmetric handshake modes for hierarchical agent relationships (orchestrator–worker)
- Group handshake: N-way compatibility for teams of agents, not just pairs

**Infrastructure**
- REST API wrapper so non-Python agents can register fingerprints and run handshakes
- Persistent watch mode: re-fingerprint agents on a schedule and surface style drift over time

---

## Contributing

CFP is open source under the MIT License. To contribute:

1. Fork the repo and create a feature branch
2. Add tests for any new behavior — `pytest tests/ -v` must stay green
3. Keep class names, feature names, and protocol phase names intact — they connect to the research paper
4. Open a pull request with a clear description of what changes and why

For larger changes (new features, protocol extensions, breaking changes to the schema), open an issue first to discuss the approach.

---

## Research

CFP is based on original research by **Chika Umeadi** at [ParallelScore](https://parallelscore.io) / Parallel Holdings. The protocol design draws on:

- Locality-sensitive hashing (random hyperplane projection, SimHash variant)
- The honeybee waggle dance as a model for pre-commitment communication
- The Islamic *isnad* chain-of-transmission as a model for reasoning provenance (V3)
- Stigmergy (indirect coordination through environmental signals) as a model for decentralized reputation (V3)

White paper and concept paper available on request.

---

## License

MIT License — see [LICENSE](LICENSE).

&copy; ParallelScore / Parallel Holdings
