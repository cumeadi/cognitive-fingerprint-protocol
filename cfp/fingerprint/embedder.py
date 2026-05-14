from __future__ import annotations

import json
from typing import Dict, List, Optional

import numpy as np

from cfp.fingerprint.extractor import FINGERPRINT_FEATURES

# Canonical, alphabetically sorted feature order.
# This constant defines the mapping from feature dict to numpy vector.
# It must never change once published — all stored fingerprints depend on it.
FEATURE_ORDER: List[str] = sorted(FINGERPRINT_FEATURES)


class LSHEmbedder:
    """Random hyperplane LSH embedder.

    Converts a feature dict into a 128-dim binary embedding suitable for
    cosine similarity search. The honeybee waggle dance analogy: the embedding
    encodes *direction* of reasoning style, not magnitude.

    The hyperplane matrix must be stable across all agents in a registry.
    Always reconstruct from the stored matrix (via from_matrix()) rather than
    regenerating when loading an existing registry.
    """

    def __init__(
        self,
        n_dimensions: int = 128,
        n_planes: int = 128,
        seed: int = 42,
        hyperplane_matrix: Optional[np.ndarray] = None,
        continuous: bool = False,
    ):
        self.n_dimensions = n_dimensions
        self.n_planes = n_planes
        self.seed = seed
        self.continuous = continuous

        if hyperplane_matrix is not None:
            self._hyperplanes = np.asarray(hyperplane_matrix, dtype=np.float64)
        else:
            rng = np.random.default_rng(seed)
            self._hyperplanes = rng.standard_normal((n_planes, len(FEATURE_ORDER)))

    @classmethod
    def from_matrix(
        cls,
        matrix: List[List[float]],
        seed: int = 42,
        continuous: bool = False,
    ) -> "LSHEmbedder":
        """Reconstruct embedder from a previously serialized hyperplane matrix.

        Use this whenever loading an existing registry so fingerprints remain
        comparable across sessions.
        """
        arr = np.array(matrix, dtype=np.float64)
        n_planes, n_features = arr.shape
        embedder = cls.__new__(cls)
        embedder.n_dimensions = n_planes
        embedder.n_planes = n_planes
        embedder.seed = seed
        embedder.continuous = continuous
        embedder._hyperplanes = arr
        return embedder

    def embed(self, features: Dict[str, float]) -> List[float]:
        """Convert feature dict → normalized vector → binary LSH embedding.

        Features are normalized with tanh before projection so that both
        bounded rates [0,1] and unbounded means are mapped to a comparable
        range without requiring population statistics.
        """
        vec = np.array(
            [features.get(k, 0.0) for k in FEATURE_ORDER], dtype=np.float64
        )
        normalized = np.tanh(vec)
        projections = self._hyperplanes @ normalized
        if self.continuous:
            # SimHash variant: continuous values in (-1, 1) capture finer style differences
            return np.tanh(projections).tolist()
        return (projections >= 0).astype(float).tolist()

    def similarity(
        self, embedding_a: List[float], embedding_b: List[float]
    ) -> float:
        """Cosine similarity between two embeddings. Returns float in [0, 1]."""
        a = np.asarray(embedding_a, dtype=np.float64)
        b = np.asarray(embedding_b, dtype=np.float64)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    def get_matrix(self) -> List[List[float]]:
        """Serialize hyperplane matrix for storage."""
        return self._hyperplanes.tolist()
