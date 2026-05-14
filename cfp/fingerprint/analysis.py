from __future__ import annotations

from typing import Dict, List

import numpy as np

from cfp.fingerprint.fingerprint import ConstitutionalFingerprint
from cfp.fingerprint.extractor import FINGERPRINT_FEATURES


class FeatureAnalyzer:
    """Population-level feature analysis for a set of agent fingerprints.

    Helps identify which features discriminate agents (high inter-agent variance)
    and which are redundant (high pairwise correlation).
    """

    def discriminative_power(
        self, fingerprints: List[ConstitutionalFingerprint]
    ) -> Dict[str, float]:
        """Inter-agent feature variance — high variance means the feature distinguishes agents."""
        if len(fingerprints) < 2:
            return {k: 0.0 for k in FINGERPRINT_FEATURES}

        keys = FINGERPRINT_FEATURES
        result: Dict[str, float] = {}
        for k in keys:
            vals = np.array([fp.features.get(k, 0.0) for fp in fingerprints], dtype=np.float64)
            result[k] = float(np.var(vals))
        return dict(sorted(result.items(), key=lambda x: x[1], reverse=True))

    def redundancy_matrix(
        self, fingerprints: List[ConstitutionalFingerprint]
    ) -> Dict[str, Dict[str, float]]:
        """Pearson correlation between features across the agent population.

        |r| > 0.9 suggests a candidate for pruning in future feature versions.
        """
        keys = FINGERPRINT_FEATURES
        n_agents = len(fingerprints)
        if n_agents < 2:
            return {a: {b: (1.0 if a == b else 0.0) for b in keys} for a in keys}

        matrix = np.array(
            [[fp.features.get(k, 0.0) for k in keys] for fp in fingerprints],
            dtype=np.float64,
        )

        corr_matrix = np.corrcoef(matrix, rowvar=False)
        if corr_matrix.ndim == 0:
            corr_matrix = np.array([[1.0]])

        result: Dict[str, Dict[str, float]] = {}
        for i, a in enumerate(keys):
            result[a] = {}
            for j, b in enumerate(keys):
                val = float(corr_matrix[i, j])
                result[a][b] = val if np.isfinite(val) else 0.0
        return result

    def report(self, fingerprints: List[ConstitutionalFingerprint]) -> str:
        """Human-readable summary: top discriminative features and redundant pairs."""
        if len(fingerprints) < 2:
            return "Not enough fingerprints for analysis (need ≥ 2)."

        lines: List[str] = []
        lines.append(f"Feature analysis — {len(fingerprints)} agent(s)")
        lines.append("")

        power = self.discriminative_power(fingerprints)
        lines.append("Top 5 discriminative features (highest inter-agent variance):")
        for i, (k, v) in enumerate(list(power.items())[:5]):
            lines.append(f"  {i+1}. {k:<40s} var={v:.4f}")

        lines.append("")
        lines.append("Redundant feature pairs (|r| > 0.9):")
        redundancy = self.redundancy_matrix(fingerprints)
        keys = FINGERPRINT_FEATURES
        found_any = False
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                r = redundancy.get(a, {}).get(b, 0.0)
                if abs(r) > 0.9:
                    lines.append(f"  {a} ↔ {b}  r={r:.3f}")
                    found_any = True
        if not found_any:
            lines.append("  (none above 0.9 threshold)")

        return "\n".join(lines)
