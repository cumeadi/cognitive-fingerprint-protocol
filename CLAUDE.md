# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install (editable, with dev deps)
python3 -m pip install -e ".[dev]"

# Run all tests
python3 -m pytest tests/ -v

# Run a single test file
python3 -m pytest tests/test_fingerprint.py -v

# Run a single test by name
python3 -m pytest tests/test_handshake.py::test_handshake_router_fx_compatible -v

# Run examples end-to-end
python3 examples/basic_fingerprint.py
python3 examples/registry_demo.py
python3 examples/handshake_demo.py
```

No linter or formatter is configured yet.

## What this is

The Cognitive Fingerprint Protocol (CFP) indexes AI agents by *how they reason* rather than what capabilities they claim. Think DNS for agent cognition: find agents by reasoning profile rather than by name or function.

Three deliverables: fingerprint pipeline, local SQLite registry, Semantic Handshake.

The class names, feature names, and protocol phase names throughout the code connect to an external white paper — preserve them exactly.

## Architecture

### Data flow

```
Agent execution → CognitiveTrace → features dict → LSH embedding → ConstitutionalFingerprint → SQLite registry
                                                                                                      ↓
                                                                                              similarity query
                                                                                              or handshake
```

### Critical constraint: hyperplane stability

Every `FingerprintStore` generates a random 128×20 hyperplane matrix on first open and persists it in the `lsh_hyperplanes` SQLite table. All fingerprints in a given DB were projected through the same matrix — they are only comparable to each other. Never instantiate `LSHEmbedder` directly when working with an existing registry; always call `store.get_embedder()` to get the stored matrix. Mixing embedders silently corrupts similarity scores.

If the feature count ever changes (e.g. adding new features), the store will raise `FingerprintSchemaError` on open rather than silently producing wrong embeddings. Old DBs must be rebuilt.

### Embedding mode

The registry defaults to continuous SimHash (`continuous=True`). Binary mode (`continuous=False`) also exists but produces similarity scores clustered too tightly for small agent populations (< ~20 agents). The `continuous` flag is persisted in `lsh_hyperplanes`.

### Feature order

`FEATURE_ORDER` in `cfp/fingerprint/embedder.py` is the alphabetically sorted list of all 20 feature names. It defines the mapping from feature dict → numpy vector. Never reorder or rename it — all stored embeddings depend on it.

### Serialization

All dataclasses (`CognitiveTrace`, `ConstitutionalFingerprint`, `ReasoningSketch`, etc.) use hand-written `to_dict()` / `from_dict()` methods — no Pydantic, no ORM. Enums serialize to their `.value` string. All list fields in `from_dict` use `data.get("field") or []` to handle missing/null gracefully.

### SketchGenerator

V1 `SketchGenerator` is fully template-based — no API calls, fully deterministic. The `anthropic_client` constructor parameter is kept for forward-compatibility but is ignored. Preferred tools are parsed from the `notes` field of a fingerprint using the convention `"tools:t1,t2,t3"`.

### Handshake compatibility formula

`SemanticHandshake._compute_compatibility()` uses three weighted components:
- `0.6 × embedding_cosine_similarity`
- `0.2 × tool_coverage_score` (Jaccard with a 0.5 floor for disjoint toolsets — pipeline agents should not be penalized for having different tools)
- `0.2 × uncertainty_alignment` (similarity, not difference — matched risk tolerance = more predictable collaboration)

PROCEED requires both A→B and B→A scores ≥ threshold (default 0.64). The score is symmetric by design.

### Test fixtures

`cfp/utils/canza_fixtures.py` provides five hand-crafted agent populations used by all tests and examples. These are illustrative (not tied to a real system). The library core has no dependency on them — only tests and examples import from `canza_fixtures`.

## Known limitations (intended V1.1+ work)

- `ClaudeAdapter` heuristics have never been validated against real Claude API responses with extended thinking — the mock fixtures in `tests/fixtures/claude_responses.py` cover the known shapes but real responses may surface edge cases
- Fingerprint versioning raises `FingerprintSchemaError` on feature-count mismatch, but there is no migration path — old DBs must be rebuilt from scratch
- `HandshakeCalibrator` grid search is O(steps³ × thresholds × outcomes) — fine for small populations, needs pruning for large ones
- Similarity gaps between agents are narrow (~0.05) with small trace populations; the 5-agent Canza fixture is the only tested population
