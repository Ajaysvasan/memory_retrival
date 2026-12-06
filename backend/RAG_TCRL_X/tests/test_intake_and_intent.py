import pytest

from core.contracts.intent import IntentType
from modules.intake.query_intake import QueryIntake
from modules.intent.heuristic_intent_classifier import HeuristicIntentClassifier


class TestQueryIntake:
    def test_process_strips_text_and_keeps_ids(self):
        q = QueryIntake().process("  hello there  ", user_id="u1", session_id="s1")
        assert q.text == "hello there"
        assert (q.user_id, q.session_id) == ("u1", "s1")

    @pytest.mark.parametrize("text", ["", "   ", None])
    def test_process_rejects_empty(self, text):
        with pytest.raises(ValueError):
            QueryIntake().process(text)

    def test_process_rejects_overlong(self):
        with pytest.raises(ValueError):
            QueryIntake().process("x" * 10001)

    def test_hash_is_deterministic_and_normalised(self, make_query):
        h1 = QueryIntake.compute_query_hash(make_query("What is AI?"))
        h2 = QueryIntake.compute_query_hash(make_query("  what is ai?  "))
        assert h1 == h2
        assert len(h1) == 16

    def test_hash_differs_for_different_queries(self, make_query):
        assert QueryIntake.compute_query_hash(
            make_query("one")
        ) != QueryIntake.compute_query_hash(make_query("two"))


class TestHeuristicIntentClassifier:
    @pytest.fixture
    def classifier(self):
        return HeuristicIntentClassifier()

    @pytest.mark.parametrize(
        "text,expected",
        [
            ("What is the capital of France?", IntentType.FACTUAL),
            ("Why does ice float", IntentType.ANALYTICAL),
            ("Compare Python versus Java", IntentType.COMPARATIVE),
            ("How to install a package, list the steps", IntentType.PROCEDURAL),
            ("Tell me about volcanoes, a quick overview", IntentType.EXPLORATORY),
            ("bananas", IntentType.UNKNOWN),
        ],
    )
    def test_classifies_intent(self, classifier, make_query, text, expected):
        assert classifier.classify(make_query(text)).intent_type is expected

    def test_unknown_has_low_confidence(self, classifier, make_query):
        assert classifier.classify(make_query("bananas")).confidence == 0.3

    def test_confidence_grows_with_matches_and_is_capped(
        self, classifier, make_query
    ):
        one = classifier.classify(make_query("Why does ice float")).confidence
        two = classifier.classify(
            make_query("Why? Explain the reason for this")
        ).confidence
        assert 0.5 < one < two <= 0.95

    def test_reasoning_reports_match_count(self, classifier, make_query):
        intent = classifier.classify(make_query("Compare Python versus Java"))
        assert intent.reasoning == "Matched 1 patterns"
