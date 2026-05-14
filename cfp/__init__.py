"""Cognitive Fingerprint Protocol — public API."""

# Trace layer
from cfp.trace.schema import (
    CognitiveTrace,
    DecisionNode,
    ToolSelectionEvent,
    BacktrackEvent,
    UncertaintyExpression,
    DecompositionNode,
    ToolSelectionReason,
    UncertaintyType,
)
from cfp.trace.collector import ClaudeAdapter, ManualAdapter

# Fingerprint pipeline
from cfp.fingerprint.extractor import FeatureExtractor, FINGERPRINT_FEATURES
from cfp.fingerprint.embedder import LSHEmbedder, FEATURE_ORDER
from cfp.fingerprint.fingerprint import ConstitutionalFingerprint, FingerprintComputer
from cfp.fingerprint.stability import FingerprintStabilityAnalyzer, StabilityReport
from cfp.fingerprint.analysis import FeatureAnalyzer

# Registry
from cfp.registry.store import FingerprintStore, FingerprintSchemaError
from cfp.registry.query import FingerprintQuery

# Semantic Handshake
from cfp.handshake.sketch import ReasoningSketch, SketchGenerator
from cfp.handshake.protocol import SemanticHandshake, HandshakeResult
from cfp.handshake.calibration import HandshakeCalibrator, OutcomeRecord, CalibrationResult

__all__ = [
    # Trace
    "CognitiveTrace", "DecisionNode", "ToolSelectionEvent", "BacktrackEvent",
    "UncertaintyExpression", "DecompositionNode", "ToolSelectionReason", "UncertaintyType",
    "ClaudeAdapter", "ManualAdapter",
    # Fingerprint
    "FeatureExtractor", "FINGERPRINT_FEATURES",
    "LSHEmbedder", "FEATURE_ORDER",
    "ConstitutionalFingerprint", "FingerprintComputer",
    "FingerprintStabilityAnalyzer", "StabilityReport",
    "FeatureAnalyzer",
    # Registry
    "FingerprintStore", "FingerprintSchemaError", "FingerprintQuery",
    # Handshake
    "ReasoningSketch", "SketchGenerator",
    "SemanticHandshake", "HandshakeResult",
    "HandshakeCalibrator", "OutcomeRecord", "CalibrationResult",
]
