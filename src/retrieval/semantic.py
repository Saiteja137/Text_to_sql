"""Dense + BM25 retrieval, with a stricter local check for cache equivalence.

Retrieval scores find useful context. They never, by themselves, authorize
reusing SQL. A separate duplicate-question classifier evaluates equivalence.
"""

from __future__ import annotations

import hashlib
import math
import re
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from .models import load_models

MIN_SEMANTIC_SCORE = 0.45
MIN_EQUIVALENCE_SCORE = 0.95


@dataclass(frozen=True)
class SemanticMatch:
    question: str
    semantic_score: float
    keyword_score: float
    score: float


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.casefold())


def _protected_values(text: str) -> tuple[list[str], list[tuple[str, str]]]:
    # These must never be lost in a vector comparison or tokenizer truncation.
    return sorted(re.findall(r"\b\d+(?:\.\d+)?\b", text)), sorted(re.findall(r"(['\"`])(.+?)\1", text))


class SemanticRetriever:
    def __init__(
        self, path: Path, workspace_id: str, models, *, model_version: str,
        min_semantic_score: float = MIN_SEMANTIC_SCORE, min_equivalence_score: float = MIN_EQUIVALENCE_SCORE,
    ):
        self.path = path
        self.workspace_id = workspace_id
        self.embedding, self.equivalence = models
        self.model_version = model_version
        self.min_semantic_score = min_semantic_score
        self.min_equivalence_score = min_equivalence_score

    def _vectors(self, questions: list[str]):
        import numpy as np

        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS memory_embeddings (
                workspace_id TEXT NOT NULL, model_version TEXT NOT NULL,
                question_hash TEXT NOT NULL, vector BLOB NOT NULL,
                PRIMARY KEY (workspace_id, model_version, question_hash)
            )""")
            keys = [hashlib.sha256(q.encode()).hexdigest() for q in questions]
            vectors = {}
            for key in keys:
                row = db.execute(
                    "SELECT vector FROM memory_embeddings WHERE workspace_id = ? AND model_version = ? AND question_hash = ?",
                    (self.workspace_id, self.model_version, key),
                ).fetchone()
                if row is not None:
                    vectors[key] = np.frombuffer(row[0], dtype=np.float32)
            missing = {key: question for key, question in zip(keys, questions) if key not in vectors}
            if missing:
                encoded = self.embedding.encode(list(missing.values()), normalize_embeddings=True, show_progress_bar=False)
                for key, vector in zip(missing, encoded):
                    vector = np.asarray(vector, dtype=np.float32)
                    vectors[key] = vector
                    db.execute("INSERT OR REPLACE INTO memory_embeddings VALUES (?, ?, ?, ?)", (
                        self.workspace_id, self.model_version, key, vector.tobytes(),
                    ))
            return np.stack([vectors[key] for key in keys])

    def rank(self, question: str, candidates: list[str]) -> list[SemanticMatch]:
        candidates = list(dict.fromkeys(candidates))
        if not candidates:
            return []
        vectors = self._vectors([question, *candidates])
        dense = vectors[1:] @ vectors[0]
        documents = [Counter(_words(text)) for text in candidates]
        average_length = sum(sum(doc.values()) for doc in documents) / len(documents) or 1
        keyword_scores = [0.0] * len(documents)
        for word in set(_words(question)):
            frequency = sum(word in doc for doc in documents)
            idf = math.log(1 + (len(documents) - frequency + 0.5) / (frequency + 0.5))
            for index, doc in enumerate(documents):
                tf = doc[word]
                denominator = tf + 1.2 * (0.25 + 0.75 * sum(doc.values()) / average_length)
                keyword_scores[index] += idf * tf * 2.2 / denominator
        maximum = max(keyword_scores) or 1
        matches = [
            SemanticMatch(text, float(similarity), lexical / maximum, 0.85 * float(similarity) + 0.15 * lexical / maximum)
            for text, similarity, lexical in zip(candidates, dense, keyword_scores)
        ]
        # A keyword match alone can still be handled by the lexical fallback.
        return sorted((match for match in matches if match.semantic_score >= self.min_semantic_score), key=lambda match: -match.score)

    def equivalent(self, question: str, candidate: str) -> tuple[bool, float, str]:
        if _protected_values(question) != _protected_values(candidate):
            return False, 0.0, "Numbers or quoted values differ."
        tokenizer = self.equivalence.tokenizer
        pairs = [(question, candidate), (candidate, question)]
        if any(len(tokenizer(a, b, truncation=False)["input_ids"]) > 512 for a, b in pairs):
            return False, 0.0, "Question pair exceeds the local verifier's context."
        scores = self.equivalence.predict(pairs, show_progress_bar=False)
        confidence = min(float(scores[0]), float(scores[1]))
        accepted = confidence >= self.min_equivalence_score
        return accepted, confidence, "Equivalent meaning." if accepted else "Meaning is related or uncertain; generate fresh SQL."


def get_semantic_retriever(settings, workspace_id: str) -> SemanticRetriever | None:
    if not settings.get("SEMANTIC_RETRIEVAL_ENABLED", True):
        return None
    directory = str(settings["SEMANTIC_MODEL_PATH"])
    models = load_models(directory)
    if models is None:
        return None
    # Updating local embedding weights invalidates stored vectors automatically.
    model_file = Path(directory) / "embedding" / "model.safetensors"
    version = f"minilm-v1:{model_file.stat().st_mtime_ns}:{model_file.stat().st_size}"
    policy = settings.get("CACHE_POLICY")
    return SemanticRetriever(
        Path(settings["STATE_DB_PATH"]),
        workspace_id,
        models,
        model_version=version,
        min_semantic_score=policy.min_semantic_score if policy else MIN_SEMANTIC_SCORE,
        min_equivalence_score=policy.min_equivalence_score if policy else MIN_EQUIVALENCE_SCORE,
    )
