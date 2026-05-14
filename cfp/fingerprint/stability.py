from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from cfp.fingerprint.embedder import LSHEmbedder, FEATURE_ORDER
from cfp.fingerprint.extractor import FeatureExtractor
from cfp.trace.schema import CognitiveTrace


@dataclass
class StabilityReport:
    agent_id: str
    trace_count: int
    stability_score: float
    feature_stability: Dict[str, float]
    recommendation: str
    bootstrap_samples: int


class FingerprintStabilityAnalyzer:
    """Bootstrap resampling to measure how stable an agent's fingerprint is.

    A fingerprint computed from too few traces may shift significantly if
    different traces are sampled. This analyzer quantifies that variance.
    """

    def __init__(
        self,
        embedder: LSHEmbedder,
        n_bootstrap: int = 50,
        seed: int = 42,
    ):
        self._embedder = embedder
        self._n_bootstrap = n_bootstrap
        self._seed = seed
        self._extractor = FeatureExtractor()

    def analyze(self, agent_id: str, traces: List[CognitiveTrace]) -> StabilityReport:
        """Bootstrap-resample traces and measure embedding variance.

        Returns a StabilityReport independent of ConstitutionalFingerprint so
        it can be used without touching the registry or persisting anything.
        """
        n = len(traces)
        rng = np.random.default_rng(self._seed)

        embeddings: List[List[float]] = []
        feature_samples: List[Dict[str, float]] = []

        for _ in range(self._n_bootstrap):
            indices = rng.choice(n, size=n, replace=True)
            sample = [traces[i] for i in indices]
            feats = self._extractor.extract(sample)
            emb = self._embedder.embed(feats)
            embeddings.append(emb)
            feature_samples.append(feats)

        stability_score = self._mean_pairwise_similarity(embeddings)
        feature_stability = self._coefficient_of_variation(feature_samples)
        recommendation = self._recommend(stability_score)

        return StabilityReport(
            agent_id=agent_id,
            trace_count=n,
            stability_score=stability_score,
            feature_stability=feature_stability,
            recommendation=recommendation,
            bootstrap_samples=self._n_bootstrap,
        )

    def _mean_pairwise_similarity(self, embeddings: List[List[float]]) -> float:
        """Mean cosine similarity across all pairs of bootstrap embeddings."""
        arrs = [np.array(e, dtype=np.float64) for e in embeddings]
        norms = [np.linalg.norm(a) for a in arrs]
        total = 0.0
        count = 0
        for i in range(len(arrs)):
            for j in range(i + 1, len(arrs)):
                if norms[i] == 0.0 or norms[j] == 0.0:
                    sim = 0.0
                else:
                    sim = float(np.dot(arrs[i], arrs[j]) / (norms[i] * norms[j]))
                total += sim
                count += 1
        return total / count if count > 0 else 1.0

    def _coefficient_of_variation(
        self, feature_samples: List[Dict[str, float]]
    ) -> Dict[str, float]:
        """Per-feature coefficient of variation (std / mean) across bootstrap samples."""
        result: Dict[str, float] = {}
        keys = list(feature_samples[0].keys()) if feature_samples else FEATURE_ORDER
        for k in keys:
            vals = np.array([s.get(k, 0.0) for s in feature_samples], dtype=np.float64)
            mean = float(np.mean(vals))
            std = float(np.std(vals))
            if abs(mean) < 1e-9:
                result[k] = 0.0
            else:
                result[k] = std / abs(mean)
        return result

    @staticmethod
    def _recommend(stability_score: float) -> str:
        if stability_score > 0.9:
            return "stable"
        if stability_score >= 0.75:
            return "marginal"
        return "insufficient"
