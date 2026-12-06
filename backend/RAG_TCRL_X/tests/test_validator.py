import pytest

from core.contracts.validation import ValidationStatus
from modules.validation.validator import Validator


@pytest.fixture
def validator(fake_embedder):
    return Validator(embedding_engine=fake_embedder)


class TestExtractClaims:
    def test_splits_sentences_and_drops_short_ones(self, validator):
        claims = validator._extract_claims(
            "Paris is the capital of France. Ok. Berlin is in Germany!"
        )
        assert claims == ["Paris is the capital of France", "Berlin is in Germany"]

    def test_drops_hedged_sentences(self, validator):
        claims = validator._extract_claims(
            "I think the moon is cheese. The moon orbits the Earth."
        )
        assert claims == ["The moon orbits the Earth"]


class TestValidate:
    def test_no_claims(self, validator, make_chunk, make_result):
        v = validator.validate("Hi.", make_result([make_chunk()]))
        assert v.status is ValidationStatus.NO_CLAIMS
        assert v.evidence_score == 0.0

    def test_too_many_claims(self, validator, make_chunk, make_result):
        answer = ". ".join(f"This is sentence number {i}" for i in range(11))
        v = validator.validate(answer, make_result([make_chunk()]))
        assert v.status is ValidationStatus.OVER_INFORMATION

    def test_too_many_words(self, validator, make_chunk, make_result):
        answer = "word " * 501
        v = validator.validate(answer, make_result([make_chunk()]))
        assert v.status is ValidationStatus.OVER_INFORMATION

    def test_no_evidence(self, validator, make_result):
        v = validator.validate("Paris is the capital of France.", make_result([]))
        assert v.status is ValidationStatus.INSUFFICIENT_EVIDENCE

    def test_supported_answer_is_valid(self, validator, make_chunk, make_result):
        v = validator.validate(
            "Paris is the capital of France.", make_result([make_chunk(chunk_id=4)])
        )
        assert v.status is ValidationStatus.VALID
        assert v.evidence_score == 1.0
        assert v.evidence_chunk_ids == frozenset({4})

    def test_unsupported_answer_is_insufficient(
        self, validator, make_chunk, make_result
    ):
        v = validator.validate(
            "Bananas grow on large tropical plants.", make_result([make_chunk()])
        )
        assert v.status is ValidationStatus.INSUFFICIENT_EVIDENCE
        assert v.evidence_score == 0.0

    def test_partially_supported_answer_score(self, validator, make_chunk, make_result):
        v = validator.validate(
            "Paris is the capital of France. Bananas grow on tropical plants.",
            make_result([make_chunk()]),
        )
        assert v.evidence_score == pytest.approx(0.5)
        assert v.status is ValidationStatus.INSUFFICIENT_EVIDENCE

    def test_contradiction_detected(self, validator, make_chunk, make_result):
        v = validator.validate(
            "The moon is not made of cheese.",
            make_result([make_chunk(text="The moon is made of cheese")]),
        )
        assert v.status is ValidationStatus.CONTRADICTION_DETECTED
        assert v.contradictions

    def test_query_irrelevant_to_evidence(
        self, validator, make_query, make_chunk, make_result
    ):
        v = validator.validate(
            "Paris is the capital of France.",
            make_result([make_chunk()]),
            make_query("Bananas grow where"),
        )
        assert v.status is ValidationStatus.INSUFFICIENT_EVIDENCE
        assert v.reasoning == "No retrieved evidence is relevant to the query."

    def test_answer_irrelevant_to_query(
        self, validator, make_query, make_chunk, make_result
    ):
        v = validator.validate(
            "Bananas grow on large tropical plants.",
            make_result(
                [make_chunk(text="Paris is the capital of France and bananas grow")]
            ),
            make_query("capital of France Paris"),
        )
        assert v.status is ValidationStatus.INSUFFICIENT_EVIDENCE
        assert v.reasoning == "Generated answer does not address the question."

    def test_query_aligned_answer_is_valid(
        self, validator, make_query, make_chunk, make_result
    ):
        v = validator.validate(
            "Paris is the capital of France.",
            make_result([make_chunk()]),
            make_query("What is the capital of France?"),
        )
        assert v.status is ValidationStatus.VALID
