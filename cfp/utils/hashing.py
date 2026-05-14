"""LSH hashing utilities.

Thin wrappers around the core LSHEmbedder for convenience — kept here
so callers don't need to import from fingerprint internals directly.
"""
from cfp.fingerprint.embedder import LSHEmbedder, FEATURE_ORDER

__all__ = ["LSHEmbedder", "FEATURE_ORDER"]
