from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Tuple

from cfp.fingerprint.fingerprint import ConstitutionalFingerprint
from cfp.fingerprint.embedder import LSHEmbedder
from cfp.handshake.sketch import ReasoningSketch, SketchGenerator


@dataclass
class HandshakeResult:
    """Outcome of a three-phase Semantic Handshake between two agents."""
    agent_a_id: str
    agent_b_id: str
    compatible: bool
    compatibility_score: float  # 0.0–1.0
    sketch_a: ReasoningSketch
    sketch_b: ReasoningSketch
    decision_reason: str
    duration_seconds: float

    def to_dict(self) -> dict:
        return {
            "agent_a_id": self.agent_a_id,
            "agent_b_id": self.agent_b_id,
            "compatible": self.compatible,
            "compatibility_score": self.compatibility_score,
            "sketch_a": self.sketch_a.to_dict(),
            "sketch_b": self.sketch_b.to_dict(),
            "decision_reason": self.decision_reason,
            "duration_seconds": self.duration_seconds,
        }


class SemanticHandshake:
    """Three-phase Semantic Handshake between two agents.

    Inspired by the honeybee waggle dance: agents exchange compressed
    reasoning sketches to verify compatibility before collaboration, just as
    bees communicate foraging direction before committing a swarm.

    Phase 1 — Intention Declaration:
        Agent A sends its ReasoningSketch for the current problem.
    Phase 2 — Approach Negotiation:
        Agent B sends its own ReasoningSketch + implicit compatibility signal.
    Phase 3 — Compatibility Decision:
        Both agents independently score compatibility.
        PROCEED if both scores ≥ threshold. DECLINE if either falls below.
    """

    def __init__(
        self,
        embedder: LSHEmbedder,
        sketch_generator: SketchGenerator,
        compatibility_threshold: float = 0.64,
        weights: Tuple[float, float, float] = (0.6, 0.2, 0.2),
    ):
        self._embedder = embedder
        self._sketch_generator = sketch_generator
        self._threshold = compatibility_threshold
        self._weights = weights

    def handshake(
        self,
        fingerprint_a: ConstitutionalFingerprint,
        fingerprint_b: ConstitutionalFingerprint,
        problem_context: str,
    ) -> HandshakeResult:
        """Execute the full three-phase handshake. Returns HandshakeResult."""
        t_start = time.time()

        # Phase 1 — Agent A declares intention
        sketch_a = self._sketch_generator.generate(fingerprint_a, problem_context)

        # Phase 2 — Agent B responds with its own approach
        sketch_b = self._sketch_generator.generate(fingerprint_b, problem_context)

        # Phase 3 — Both independently score compatibility
        score_a, explanation_a = self._compute_compatibility(
            sketch_a, sketch_b, fingerprint_a, fingerprint_b
        )
        score_b, explanation_b = self._compute_compatibility(
            sketch_b, sketch_a, fingerprint_b, fingerprint_a
        )

        combined_score = (score_a + score_b) / 2.0
        compatible = score_a >= self._threshold and score_b >= self._threshold

        verdict = "PROCEED" if compatible else "DECLINE"
        decision_reason = (
            f"{verdict}: A→B score={score_a:.3f}, B→A score={score_b:.3f}, "
            f"combined={combined_score:.3f} (threshold={self._threshold})"
        )

        return HandshakeResult(
            agent_a_id=fingerprint_a.agent_id,
            agent_b_id=fingerprint_b.agent_id,
            compatible=compatible,
            compatibility_score=combined_score,
            sketch_a=sketch_a,
            sketch_b=sketch_b,
            decision_reason=decision_reason,
            duration_seconds=time.time() - t_start,
        )

    def _compute_compatibility(
        self,
        sketch_self: ReasoningSketch,
        sketch_other: ReasoningSketch,
        fp_self: ConstitutionalFingerprint,
        fp_other: ConstitutionalFingerprint,
    ) -> tuple:
        """Compute compatibility score from self's perspective toward other.

        Three components:
        1. Embedding cosine similarity (0.6 weight) — are reasoning styles compatible?
        2. Tool coverage score (0.2 weight) — Jaccard with neutral floor for pipeline agents
        3. Uncertainty alignment (0.2 weight) — matched risk tolerance signals reliable collaboration
        """
        # 1. Embedding similarity
        emb_sim = self._embedder.similarity(fp_self.embedding, fp_other.embedding)

        # 2. Tool coverage — floor at 0.5 for completely disjoint toolsets (pipeline-compatible),
        # scaling to 1.0 for fully shared toolsets.
        tools_a = set(sketch_self.preferred_tools)
        tools_b = set(sketch_other.preferred_tools)
        if not tools_a and not tools_b:
            jaccard = 1.0  # Neither has specific tools — no conflict
        elif not tools_a or not tools_b:
            jaccard = 0.0  # One has tools, other doesn't — neutral but unknown
        else:
            intersection = len(tools_a & tools_b)
            union = len(tools_a | tools_b)
            jaccard = intersection / union if union > 0 else 1.0
        tool_score = 0.5 + 0.5 * jaccard  # maps [0,1] → [0.5, 1.0]

        # 3. Uncertainty alignment — agents with similar uncertainty profiles collaborate
        # more predictably: matched risk tolerance avoids confidence/doubt friction.
        unc_self = fp_self.features.get("uncertainty_expression_rate", 0.0)
        unc_other = fp_other.features.get("uncertainty_expression_rate", 0.0)
        uncertainty_alignment = 1.0 - abs(unc_self - unc_other)

        w1, w2, w3 = self._weights
        score = (w1 * emb_sim) + (w2 * tool_score) + (w3 * uncertainty_alignment)
        explanation = (
            f"emb_sim={emb_sim:.3f}, tool_score={tool_score:.3f}, "
            f"unc_alignment={uncertainty_alignment:.3f} → score={score:.3f}"
        )
        return score, explanation
