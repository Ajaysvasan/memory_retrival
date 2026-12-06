from datetime import datetime

import pytest

from core.contracts.decision import ActionType, Decision
from core.contracts.intent import Intent, IntentType
from core.contracts.phase_a_decision import PhaseADecision
from core.contracts.query import Query
from core.contracts.retrieval_plan import RetrievalPlan
from core.contracts.retrieve_result import RetrieveResult
from core.contracts.retrieved_chunk import RetrievedChunk
from core.contracts.validation import Validation, ValidationStatus
from core.errors.refusal_reason import RefusalReason


class TestQuery:
    def test_normalized_text_strips_and_lowercases(self):
        q = Query(text="  Hello World  ", timestamp=datetime.now())
        assert q.normalized_text == "hello world"

    @pytest.mark.parametrize("text", ["", "   ", "\n\t"])
    def test_rejects_empty_text(self, text):
        with pytest.raises(ValueError):
            Query(text=text, timestamp=datetime.now())

    def test_rejects_overlong_text(self):
        with pytest.raises(ValueError):
            Query(text="a" * 10001, timestamp=datetime.now())

    def test_accepts_max_length_text(self):
        assert len(Query(text="a" * 10000, timestamp=datetime.now()).text) == 10000

    def test_is_immutable(self, make_query):
        q = make_query()
        with pytest.raises(Exception):
            q.text = "changed"


class TestIntent:
    @pytest.mark.parametrize("confidence", [-0.01, 1.01])
    def test_rejects_out_of_range_confidence(self, confidence):
        with pytest.raises(ValueError):
            Intent(intent_type=IntentType.FACTUAL, confidence=confidence)

    @pytest.mark.parametrize(
        "confidence,expected", [(0.69, False), (0.7, True), (1.0, True)]
    )
    def test_is_confident_threshold(self, confidence, expected):
        assert Intent(IntentType.FACTUAL, confidence).is_confident is expected


class TestDecision:
    def test_valid_decision(self):
        d = Decision(ActionType.USE_CACHE, 0.5, (0.0, 1.0))
        assert d.action is ActionType.USE_CACHE

    @pytest.mark.parametrize("confidence", [-0.1, 1.5])
    def test_rejects_out_of_range_confidence(self, confidence):
        with pytest.raises(ValueError):
            Decision(ActionType.REFUSE, confidence, ())


class TestRetrievalPlan:
    def test_cache_key_is_order_independent(self, make_plan):
        a = make_plan(topic_ids=(3, 1, 2))
        b = make_plan(topic_ids=(1, 2, 3))
        assert a.cache_key == b.cache_key == "abc123::1,2,3::5"

    def test_rejects_zero_max_chunks(self, make_plan):
        with pytest.raises(ValueError):
            make_plan(max_chunks=0)

    def test_rejects_empty_topics(self, make_plan):
        with pytest.raises(ValueError):
            make_plan(topic_ids=())


class TestRetrievedChunk:
    @pytest.mark.parametrize("score", [-0.1, 1.1])
    def test_rejects_out_of_range_score(self, make_chunk, score):
        with pytest.raises(ValueError):
            make_chunk(score=score)

    def test_rejects_negative_id(self, make_chunk):
        with pytest.raises(ValueError):
            make_chunk(chunk_id=-1)

    def test_rejects_blank_text(self, make_chunk):
        with pytest.raises(ValueError):
            make_chunk(text="   ")

    def test_is_relevant_uses_similarity_threshold(self, make_chunk):
        from config import Config

        assert make_chunk(score=Config.SIMILARITY_THRESHOLD).is_relevant
        assert not make_chunk(score=Config.SIMILARITY_THRESHOLD - 0.01).is_relevant


class TestRetrieveResult:
    def test_num_chunks_and_avg_similarity(self, make_chunk, make_result):
        result = make_result([make_chunk(0, score=0.4), make_chunk(1, score=0.8)])
        assert result.num_chunks == 2
        assert result.avg_similarity == pytest.approx(0.6)

    def test_avg_similarity_of_empty_result_is_zero(self, make_result):
        assert make_result([]).avg_similarity == 0.0

    def test_rejects_negative_values(self):
        with pytest.raises(ValueError):
            RetrieveResult((), False, -1, 0.0)
        with pytest.raises(ValueError):
            RetrieveResult((), False, 0, -1.0)


class TestValidation:
    def test_valid_status(self, make_validation):
        v = make_validation()
        assert v.is_valid and not v.should_refuse

    @pytest.mark.parametrize(
        "status", [s for s in ValidationStatus if s is not ValidationStatus.VALID]
    )
    def test_non_valid_status_refuses(self, make_validation, status):
        v = make_validation(status=status)
        assert not v.is_valid and v.should_refuse

    def test_rejects_out_of_range_score(self, make_validation):
        with pytest.raises(ValueError):
            make_validation(score=1.5)


class TestPhaseADecision:
    def test_requires_reason_when_not_proceeding(self, make_intent, make_plan):
        with pytest.raises(ValueError):
            PhaseADecision(make_intent(), make_plan(), should_proceed=False)

    def test_refusal_with_reason(self, make_intent, make_plan):
        d = PhaseADecision(make_intent(), make_plan(), False, refusal_reason="nope")
        assert d.refusal_reason == "nope"


class TestRefusalReason:
    @pytest.mark.parametrize("reason", list(RefusalReason))
    def test_every_reason_has_specific_message(self, reason):
        msg = reason.to_message()
        assert msg and msg != "I cannot answer this question."
