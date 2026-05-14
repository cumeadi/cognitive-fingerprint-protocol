from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List

from cfp.fingerprint.extractor import FeatureExtractor
from cfp.fingerprint.embedder import LSHEmbedder
from cfp.trace.schema import CognitiveTrace


@dataclass
class ConstitutionalFingerprint:
    """Stable, comparable representation of an agent's reasoning style.

    The name references constitutional AI — this fingerprint captures the
    deep structure of how an agent reasons, not just surface behavior.
    """
    agent_id: str
    computed_at: float
    trace_count: int

    features: Dict[str, float]
    embedding: List[float]

    version: str = "cfp-1"
    notes: str = ""

    def to_dict(self) -> dict:
        return {
            "agent_id": self.agent_id,
            "computed_at": self.computed_at,
            "trace_count": self.trace_count,
            "features": dict(self.features),
            "embedding": list(self.embedding),
            "version": self.version,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ConstitutionalFingerprint":
        return cls(
            agent_id=data["agent_id"],
            computed_at=data["computed_at"],
            trace_count=data["trace_count"],
            features=data["features"],
            embedding=data["embedding"],
            version=data.get("version", "cfp-1"),
            notes=data.get("notes", ""),
        )


class FingerprintComputer:
    """Compute a ConstitutionalFingerprint from a set of CognitiveTraces."""

    def __init__(self, embedder: LSHEmbedder = None):
        self.extractor = FeatureExtractor()
        self.embedder = embedder or LSHEmbedder()

    def compute(
        self,
        agent_id: str,
        traces: List[CognitiveTrace],
        notes: str = "",
    ) -> ConstitutionalFingerprint:
        features = self.extractor.extract(traces)
        embedding = self.embedder.embed(features)
        return ConstitutionalFingerprint(
            agent_id=agent_id,
            computed_at=time.time(),
            trace_count=len(traces),
            features=features,
            embedding=embedding,
            notes=notes,
        )
