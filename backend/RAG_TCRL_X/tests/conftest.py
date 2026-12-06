"""Shared fixtures for the RAG_TCRL_X test suite.

The package uses top-level imports such as ``from config import Config`` and
``from core.contracts.query import Query``, so the RAG_TCRL_X directory itself
must be on ``sys.path``.
"""

import os
import re
import sys
import zlib
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

RAG_DIR = Path(__file__).resolve().parent.parent
if str(RAG_DIR) not in sys.path:
    sys.path.insert(0, str(RAG_DIR))

from config import Config  # noqa: E402
from core.contracts.intent import Intent, IntentType  # noqa: E402
from core.contracts.query import Query  # noqa: E402
from core.contracts.retrieval_plan import RetrievalPlan  # noqa: E402
from core.contracts.retrieve_result import RetrieveResult  # noqa: E402
from core.contracts.retrieved_chunk import RetrievedChunk  # noqa: E402
from core.contracts.validation import Validation, ValidationStatus  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _isolate_logs(tmp_path_factory):
    """The Logger singleton writes to ./logs; keep that out of the repo."""
    original = os.getcwd()
    os.chdir(tmp_path_factory.mktemp("run"))
    yield
    os.chdir(original)


@pytest.fixture(autouse=True)
def _force_cpu(monkeypatch):
    monkeypatch.setattr(Config, "FORCE_CPU", True)


class FakeEmbeddingEngine:
    """Deterministic bag-of-words embedder producing L2-normalised vectors.

    Identical texts have cosine similarity 1.0 and texts with no shared words
    have similarity 0.0, which makes validator thresholds easy to reason about.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vec[zlib.crc32(word.encode()) % self.dim] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def embed_texts(self, texts):
        return np.stack([self._embed(t) for t in texts])

    def embed_query(self, text):
        return self._embed(text)


@pytest.fixture
def fake_embedder():
    return FakeEmbeddingEngine()


@pytest.fixture
def make_query():
    def _make(text="What is the capital of France?"):
        return Query(text=text, timestamp=datetime.now())

    return _make


@pytest.fixture
def make_chunk():
    def _make(chunk_id=0, text="Paris is the capital of France", score=0.9, topic_id=0):
        return RetrievedChunk(
            chunk_id=chunk_id,
            text=text,
            topic_id=topic_id,
            similarity_score=score,
            chunk_index=chunk_id,
            source_doc="doc.txt",
        )

    return _make


@pytest.fixture
def make_result():
    def _make(chunks=(), from_cache=False):
        return RetrieveResult(
            chunks=tuple(chunks),
            from_cache=from_cache,
            total_searched=len(chunks),
            retrieval_time_ms=1.0,
        )

    return _make


@pytest.fixture
def make_plan():
    def _make(query_hash="abc123", topic_ids=(0, 1), max_chunks=5, use_cache=True):
        return RetrievalPlan(
            query_hash=query_hash,
            topic_ids=frozenset(topic_ids),
            max_chunks=max_chunks,
            use_cache=use_cache,
            use_ann=True,
            expand_topics=False,
        )

    return _make


@pytest.fixture
def make_validation():
    def _make(
        status=ValidationStatus.VALID,
        score=0.9,
        claims=("Paris is the capital of France",),
        evidence_ids=(0,),
        contradictions=(),
    ):
        return Validation(
            status=status,
            evidence_score=score,
            claims=tuple(claims),
            evidence_chunk_ids=frozenset(evidence_ids),
            contradictions=tuple(contradictions),
        )

    return _make


@pytest.fixture
def make_intent():
    def _make(intent_type=IntentType.FACTUAL, confidence=0.8):
        return Intent(intent_type=intent_type, confidence=confidence)

    return _make
