from __future__ import annotations

import json
import sqlite3
from typing import Dict, List, Optional

from cfp.fingerprint.fingerprint import ConstitutionalFingerprint
from cfp.fingerprint.embedder import LSHEmbedder, FEATURE_ORDER

_SCHEMA = """
CREATE TABLE IF NOT EXISTS fingerprints (
    agent_id      TEXT PRIMARY KEY,
    computed_at   REAL,
    trace_count   INTEGER,
    features_json TEXT,
    embedding_json TEXT,
    version       TEXT,
    notes         TEXT
);

CREATE TABLE IF NOT EXISTS lsh_hyperplanes (
    id          INTEGER PRIMARY KEY,
    matrix_json TEXT,
    n_dimensions INTEGER,
    seed        INTEGER,
    continuous  INTEGER DEFAULT 1,
    n_features  INTEGER
);
"""


class FingerprintSchemaError(Exception):
    """Raised when a registry DB was built with a different feature set."""


class FingerprintStore:
    """SQLite-backed fingerprint store.

    On first open, generates and persists the LSH hyperplane matrix so that
    all fingerprints stored in this database are comparable across sessions.
    On subsequent opens, reconstructs the embedder from the stored matrix.
    """

    def __init__(self, db_path: str = "cfp_registry.db"):
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._embedder = self._load_or_create_embedder()

    def _init_schema(self) -> None:
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def _load_or_create_embedder(self) -> LSHEmbedder:
        # Add n_features column to existing DBs that predate versioning
        try:
            self._conn.execute("ALTER TABLE lsh_hyperplanes ADD COLUMN n_features INTEGER")
            self._conn.commit()
        except sqlite3.OperationalError:
            pass  # column already exists

        row = self._conn.execute(
            "SELECT matrix_json, n_dimensions, seed, continuous, n_features FROM lsh_hyperplanes WHERE id = 1"
        ).fetchone()

        if row:
            stored_n = row["n_features"]
            current_n = len(FEATURE_ORDER)
            if stored_n is not None and stored_n != current_n:
                raise FingerprintSchemaError(
                    f"Registry was built with {stored_n} features but the current "
                    f"FEATURE_ORDER has {current_n}. Rebuild the registry from scratch."
                )
            matrix = json.loads(row["matrix_json"])
            continuous = bool(row["continuous"]) if "continuous" in row.keys() else True
            return LSHEmbedder.from_matrix(matrix, seed=row["seed"], continuous=continuous)

        # First open — generate and persist (use continuous SimHash variant by default)
        embedder = LSHEmbedder(seed=42, continuous=True)
        self._conn.execute(
            "INSERT INTO lsh_hyperplanes (id, matrix_json, n_dimensions, seed, continuous, n_features) "
            "VALUES (1, ?, ?, ?, ?, ?)",
            (
                json.dumps(embedder.get_matrix()),
                embedder.n_dimensions,
                embedder.seed,
                int(embedder.continuous),
                len(FEATURE_ORDER),
            ),
        )
        self._conn.commit()
        return embedder

    def get_embedder(self) -> LSHEmbedder:
        """Return the embedder tied to this registry's hyperplane matrix."""
        return self._embedder

    def save(self, fingerprint: ConstitutionalFingerprint) -> None:
        """Upsert a fingerprint. If agent_id exists, replace."""
        self._conn.execute(
            """INSERT OR REPLACE INTO fingerprints
               (agent_id, computed_at, trace_count, features_json, embedding_json, version, notes)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                fingerprint.agent_id,
                fingerprint.computed_at,
                fingerprint.trace_count,
                json.dumps(fingerprint.features),
                json.dumps(fingerprint.embedding),
                fingerprint.version,
                fingerprint.notes,
            ),
        )
        self._conn.commit()

    def get(self, agent_id: str) -> Optional[ConstitutionalFingerprint]:
        row = self._conn.execute(
            "SELECT * FROM fingerprints WHERE agent_id = ?", (agent_id,)
        ).fetchone()
        if row is None:
            return None
        return self._row_to_fingerprint(row)

    def list_agents(self) -> List[str]:
        rows = self._conn.execute("SELECT agent_id FROM fingerprints ORDER BY agent_id").fetchall()
        return [r["agent_id"] for r in rows]

    def delete(self, agent_id: str) -> bool:
        cursor = self._conn.execute(
            "DELETE FROM fingerprints WHERE agent_id = ?", (agent_id,)
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def all_embeddings(self) -> Dict[str, List[float]]:
        """Return {agent_id: embedding} for all registered agents. Used by query layer."""
        rows = self._conn.execute("SELECT agent_id, embedding_json FROM fingerprints").fetchall()
        return {r["agent_id"]: json.loads(r["embedding_json"]) for r in rows}

    def close(self) -> None:
        self._conn.close()

    @staticmethod
    def _row_to_fingerprint(row: sqlite3.Row) -> ConstitutionalFingerprint:
        return ConstitutionalFingerprint(
            agent_id=row["agent_id"],
            computed_at=row["computed_at"],
            trace_count=row["trace_count"],
            features=json.loads(row["features_json"]),
            embedding=json.loads(row["embedding_json"]),
            version=row["version"],
            notes=row["notes"],
        )
