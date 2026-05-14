from __future__ import annotations

from typing import List, Tuple

from cfp.fingerprint.fingerprint import ConstitutionalFingerprint
from cfp.fingerprint.embedder import LSHEmbedder
from cfp.registry.store import FingerprintStore


class FingerprintQuery:
    """Nearest-neighbor search over stored fingerprints.

    V1 is brute-force O(n) — fine up to ~10K agents.
    Uses the store's own embedder to guarantee hyperplane consistency.
    """

    def __init__(self, store: FingerprintStore, embedder: LSHEmbedder = None):
        self._store = store
        self._embedder = embedder or store.get_embedder()

    def find_similar(
        self,
        query_fingerprint: ConstitutionalFingerprint,
        top_k: int = 5,
        min_similarity: float = 0.0,
    ) -> List[Tuple[str, float]]:
        """Return (agent_id, similarity_score) sorted by similarity desc.

        Excludes the query agent itself from results.
        """
        if top_k == 0:
            return []

        all_embeddings = self._store.all_embeddings()
        scores = []
        for agent_id, embedding in all_embeddings.items():
            if agent_id == query_fingerprint.agent_id:
                continue
            sim = self._embedder.similarity(query_fingerprint.embedding, embedding)
            if sim >= min_similarity:
                scores.append((agent_id, sim))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def find_complementary(
        self,
        query_fingerprint: ConstitutionalFingerprint,
        top_k: int = 5,
    ) -> List[Tuple[str, float]]:
        """Return agents with DISSIMILAR profiles — useful for finding
        agents with complementary cognitive styles.

        Score is inverted similarity: 1.0 = maximally different reasoning style.
        """
        if top_k == 0:
            return []

        all_embeddings = self._store.all_embeddings()
        scores = []
        for agent_id, embedding in all_embeddings.items():
            if agent_id == query_fingerprint.agent_id:
                continue
            sim = self._embedder.similarity(query_fingerprint.embedding, embedding)
            complementary_score = 1.0 - sim
            scores.append((agent_id, complementary_score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]
