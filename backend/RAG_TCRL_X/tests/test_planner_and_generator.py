import pytest

from config import Config
from core.contracts.intent import IntentType
from modules.generation.generator_adaptor import GeneratorAdaptor
from modules.intake.query_intake import QueryIntake
from modules.planning.retrival_planner import RetrievalPlanner


class TestRetrievalPlanner:
    @pytest.mark.parametrize(
        "intent_type,topics,chunks",
        [
            (IntentType.FACTUAL, 3, Config.TOP_K),
            (IntentType.ANALYTICAL, 4, Config.TOP_K + 2),
            (IntentType.COMPARATIVE, 5, Config.TOP_K + 3),
            (IntentType.PROCEDURAL, 3, Config.TOP_K + 2),
            (IntentType.EXPLORATORY, 6, Config.TOP_K + 5),
            (IntentType.UNKNOWN, 5, Config.TOP_K),
        ],
    )
    def test_plan_depends_on_intent(
        self, make_query, make_intent, intent_type, topics, chunks
    ):
        plan = RetrievalPlanner(num_topics=10).create_plan(
            make_query(), make_intent(intent_type), {}
        )
        assert plan.topic_ids == frozenset(range(topics))
        assert plan.max_chunks == chunks

    def test_defaults_when_rl_decisions_empty(self, make_query, make_intent):
        plan = RetrievalPlanner(10).create_plan(make_query(), make_intent(), {})
        assert plan.use_cache and plan.use_ann and not plan.expand_topics

    def test_rl_decisions_are_honoured(self, make_query, make_intent):
        plan = RetrievalPlanner(10).create_plan(
            make_query(),
            make_intent(IntentType.FACTUAL),
            {"use_cache": False, "use_ann": False, "expand_topics": True},
        )
        assert not plan.use_cache and not plan.use_ann and plan.expand_topics
        assert len(plan.topic_ids) == 5  # 3 + 2 expansion

    def test_topics_capped_by_num_topics(self, make_query, make_intent):
        plan = RetrievalPlanner(num_topics=2).create_plan(
            make_query(), make_intent(IntentType.EXPLORATORY), {"expand_topics": True}
        )
        assert plan.topic_ids == frozenset({0, 1})

    def test_plan_uses_query_hash(self, make_query, make_intent):
        q = make_query()
        plan = RetrievalPlanner(10).create_plan(q, make_intent(), {})
        assert plan.query_hash == QueryIntake.compute_query_hash(q)


class TestGeneratorAdaptor:
    def test_no_chunks_returns_fallback(self, make_query, make_result):
        answer = GeneratorAdaptor().generate(make_query(), make_result([]))
        assert "don't have enough information" in answer

    def test_uses_only_top_three_chunks(self, make_query, make_chunk, make_result):
        chunks = [make_chunk(i, text=f"chunk number {i} text") for i in range(5)]
        answer = GeneratorAdaptor().generate(make_query(), make_result(chunks))
        assert answer.startswith("Based on the available information:")
        for i in range(3):
            assert f"chunk number {i} text" in answer
        assert "chunk number 3" not in answer and "chunk number 4" not in answer

    def test_generate_refusal(self):
        assert GeneratorAdaptor().generate_refusal("Because.") == (
            "I cannot answer this question. Because."
        )
