from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from cfp.fingerprint.embedder import LSHEmbedder
from cfp.fingerprint.fingerprint import ConstitutionalFingerprint
from cfp.handshake.sketch import ReasoningSketch


@dataclass
class OutcomeRecord:
    """A single observed collaboration outcome used to calibrate weights."""
    fingerprint_a: ConstitutionalFingerprint
    fingerprint_b: ConstitutionalFingerprint
    sketch_a: ReasoningSketch
    sketch_b: ReasoningSketch
    actual_compatible: bool


@dataclass
class CalibrationResult:
    weights: Tuple[float, float, float]
    threshold: float
    accuracy: float
    n_samples: int


class HandshakeCalibrator:
    """Grid search over compatibility weights + threshold to maximise accuracy.

    The three weights correspond to (embedding_similarity, tool_coverage,
    uncertainty_alignment) and are constrained to sum to 1.0.
    """

    def __init__(self, embedder: LSHEmbedder):
        self._embedder = embedder

    def calibrate(
        self,
        outcomes: List[OutcomeRecord],
        weight_grid_steps: int = 10,
        threshold_range: Tuple[float, float] = (0.4, 0.8),
    ) -> CalibrationResult:
        """Find weights + threshold maximising accuracy on observed outcomes."""
        if not outcomes:
            return CalibrationResult(
                weights=(0.6, 0.2, 0.2), threshold=0.65, accuracy=0.0, n_samples=0
            )

        step = 1.0 / weight_grid_steps
        n_thresh = weight_grid_steps
        thresh_step = (threshold_range[1] - threshold_range[0]) / max(n_thresh - 1, 1)
        thresholds = [
            threshold_range[0] + i * thresh_step for i in range(n_thresh)
        ]

        best_acc = -1.0
        best_weights: Tuple[float, float, float] = (0.6, 0.2, 0.2)
        best_threshold = 0.65

        weight_triples = []
        w1 = 0.0
        while w1 <= 1.0 + 1e-9:
            w2 = 0.0
            while w2 <= 1.0 - w1 + 1e-9:
                w3 = round(1.0 - w1 - w2, 10)
                if -1e-9 <= w3 <= 1.0 + 1e-9:
                    weight_triples.append((round(w1, 10), round(w2, 10), round(max(0.0, w3), 10)))
                w2 = round(w2 + step, 10)
            w1 = round(w1 + step, 10)

        precomputed = [self._score_components(o) for o in outcomes]

        for w1, w2, w3 in weight_triples:
            for threshold in thresholds:
                correct = 0
                for (emb_sim, tool_cov, unc_align), outcome in zip(precomputed, outcomes):
                    score = w1 * emb_sim + w2 * tool_cov + w3 * unc_align
                    predicted = score >= threshold
                    if predicted == outcome.actual_compatible:
                        correct += 1
                acc = correct / len(outcomes)
                if acc > best_acc:
                    best_acc = acc
                    best_weights = (w1, w2, w3)
                    best_threshold = threshold

        return CalibrationResult(
            weights=best_weights,
            threshold=best_threshold,
            accuracy=best_acc,
            n_samples=len(outcomes),
        )

    def _score_components(self, outcome: OutcomeRecord) -> Tuple[float, float, float]:
        emb_sim = self._embedder.similarity(
            outcome.fingerprint_a.embedding, outcome.fingerprint_b.embedding
        )

        tools_a = set(outcome.sketch_a.preferred_tools)
        tools_b = set(outcome.sketch_b.preferred_tools)
        if not tools_a and not tools_b:
            tool_cov = 1.0
        else:
            union = tools_a | tools_b
            intersection = tools_a & tools_b
            jaccard = len(intersection) / len(union) if union else 0.0
            tool_cov = 0.5 + 0.5 * jaccard

        unc_a = outcome.fingerprint_a.features.get("uncertainty_expression_rate", 0.0)
        unc_b = outcome.fingerprint_b.features.get("uncertainty_expression_rate", 0.0)
        unc_align = 1.0 - abs(unc_a - unc_b)

        return emb_sim, tool_cov, unc_align
