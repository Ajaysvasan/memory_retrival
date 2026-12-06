from types import SimpleNamespace

import numpy as np
import pytest

from data.faiss_indexer import FAISSIndexer
from data.retrieval_engine import RetrievalEngine

TEXTS = [
    "Paris is the capital of France",
    "Berlin is the capital of Germany",
    "Photosynthesis converts light into chemical energy",
    "Mitochondria are the powerhouse of the cell",
]
TOPICS = np.array([0, 0, 1, 1])


@pytest.fixture
def indexer(fake_embedder):
    idx = FAISSIndexer(embedding_dim=fake_embedder.dim)
    idx.build_indexes(fake_embedder.embed_texts(TEXTS), TOPICS, [10, 11, 12, 13])
    return idx


@pytest.fixture
def engine(fake_embedder, indexer):
    chunks = [
        SimpleNamespace(chunk_id=10 + i, text=t, chunk_index=i, source_doc="doc.txt")
        for i, t in enumerate(TEXTS)
    ]
    return RetrievalEngine(fake_embedder, indexer, chunks)


class TestFAISSIndexer:
    def test_builds_one_index_per_topic(self, indexer):
        assert set(indexer.indexes) == {0, 1}
        assert indexer.topic_chunk_maps == {0: [10, 11], 1: [12, 13]}

    def test_exact_match_ranks_first_with_similarity_one(self, indexer, fake_embedder):
        results = indexer.search(fake_embedder.embed_query(TEXTS[2]), [0, 1], k=4)
        assert results[0][0] == 12
        assert results[0][1] == pytest.approx(1.0)
        assert results[0][2] == 1
        sims = [r[1] for r in results]
        assert sims == sorted(sims, reverse=True)

    def test_search_respects_topics_and_k(self, indexer, fake_embedder):
        results = indexer.search(fake_embedder.embed_query(TEXTS[2]), [0], k=1)
        assert len(results) == 1
        assert results[0][2] == 0

    def test_unknown_topic_is_skipped(self, indexer, fake_embedder):
        assert indexer.search(fake_embedder.embed_query("x"), [42], k=3) == []

    def test_search_without_indexes_raises(self, fake_embedder):
        with pytest.raises(RuntimeError):
            FAISSIndexer(fake_embedder.dim).search(np.zeros(fake_embedder.dim), [0], 1)

    def test_save_and_load(self, indexer, fake_embedder, tmp_path):
        indexer.save_indexes(tmp_path / "idx")
        loaded = FAISSIndexer(fake_embedder.dim)
        loaded.load_indexes(tmp_path / "idx")
        q = fake_embedder.embed_query(TEXTS[0])
        assert loaded.search(q, [0, 1], 2) == indexer.search(q, [0, 1], 2)

    def test_load_missing_dir_raises(self, fake_embedder, tmp_path):
        with pytest.raises(FileNotFoundError):
            FAISSIndexer(fake_embedder.dim).load_indexes(tmp_path / "missing")


class TestRetrievalEngine:
    def test_retrieves_best_chunk(self, engine, make_query, make_plan):
        result = engine.retrieve(
            make_query("capital of France Paris"), make_plan(topic_ids=(0, 1), max_chunks=2)
        )
        assert result.num_chunks == 2
        assert result.chunks[0].chunk_id == 10
        assert result.chunks[0].source_doc == "doc.txt"
        assert result.total_searched == 4
        assert not result.from_cache

    def test_skips_chunks_missing_from_store(self, engine, make_query, make_plan):
        del engine.chunks[10]
        result = engine.retrieve(
            make_query("capital of France Paris"), make_plan(topic_ids=(0,), max_chunks=2)
        )
        assert [c.chunk_id for c in result.chunks] == [11]

    def test_unknown_topics_yield_empty_result(self, engine, make_query, make_plan):
        result = engine.retrieve(make_query("anything"), make_plan(topic_ids=(9,)))
        assert result.num_chunks == 0
        assert result.total_searched == 0
