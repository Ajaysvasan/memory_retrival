from datetime import datetime, timedelta

import pytest

from config import Config
from core.contracts.validation import ValidationStatus
from modules.memory_gate.mutation_gate import MutationGate


@pytest.fixture
def gate(tmp_path):
    return MutationGate(tmp_path / "cache.pkl", tmp_path / "beliefs.pkl")


class TestCache:
    def test_miss_on_empty_cache(self, gate, make_plan):
        assert gate.check_cache(make_plan()) is None

    def test_admit_then_hit(self, gate, make_plan, make_validation):
        plan = make_plan()
        gate.admit_to_cache(plan, {1, 2}, make_validation(score=0.9))
        assert gate.check_cache(plan) == frozenset({1, 2})
        assert gate.cache[plan.cache_key].hit_count == 2

    def test_check_skipped_when_plan_disables_cache(
        self, gate, make_plan, make_validation
    ):
        gate.admit_to_cache(make_plan(), {1}, make_validation())
        assert gate.check_cache(make_plan(use_cache=False)) is None

    def test_low_evidence_not_admitted(self, gate, make_plan, make_validation):
        score = Config.CACHE_ADMISSION_THRESHOLD - 0.01
        gate.admit_to_cache(make_plan(), {1}, make_validation(score=score))
        assert gate.cache == {}

    def test_readmission_bumps_hit_count_without_replacing(
        self, gate, make_plan, make_validation
    ):
        plan = make_plan()
        gate.admit_to_cache(plan, {1}, make_validation())
        gate.admit_to_cache(plan, {99}, make_validation())
        entry = gate.cache[plan.cache_key]
        assert entry.chunk_ids == frozenset({1})
        assert entry.hit_count == 2

    def test_expired_entry_is_dropped_on_check(self, gate, make_plan, make_validation):
        plan = make_plan()
        gate.admit_to_cache(plan, {1}, make_validation())
        gate.cache[plan.cache_key].created_at = datetime.now() - timedelta(
            seconds=Config.CACHE_TTL_SECONDS + 1
        )
        assert gate.check_cache(plan) is None
        assert plan.cache_key not in gate.cache

    def test_evict_expired_keeps_fresh_entries(self, gate, make_plan, make_validation):
        old, fresh = make_plan(query_hash="old"), make_plan(query_hash="fresh")
        gate.admit_to_cache(old, {1}, make_validation())
        gate.admit_to_cache(fresh, {2}, make_validation())
        gate.cache[old.cache_key].created_at -= timedelta(
            seconds=Config.CACHE_TTL_SECONDS + 1
        )
        gate.evict_expired()
        assert list(gate.cache) == [fresh.cache_key]


class TestBeliefs:
    def test_creates_belief_per_claim(self, gate, make_validation):
        gate.create_beliefs(make_validation(claims=("claim one", "claim two")))
        assert len(gate.beliefs) == 2
        assert all(
            b.confidence == Config.INITIAL_CONFIDENCE for b in gate.beliefs.values()
        )

    def test_invalid_validation_creates_nothing(self, gate, make_validation):
        gate.create_beliefs(
            make_validation(status=ValidationStatus.INSUFFICIENT_EVIDENCE)
        )
        assert gate.beliefs == {}

    def test_repeated_claim_raises_confidence_capped_at_one(
        self, gate, make_validation
    ):
        v = make_validation(claims=("same claim",))
        for _ in range(10):
            gate.create_beliefs(v)
        (belief,) = gate.beliefs.values()
        assert belief.confidence == 1.0

    def test_contradiction_revises_belief_and_invalidates_cache(
        self, gate, make_plan, make_validation
    ):
        overlapping, unrelated = make_plan(query_hash="a"), make_plan(query_hash="b")
        gate.admit_to_cache(overlapping, {1, 2}, make_validation())
        gate.admit_to_cache(unrelated, {7}, make_validation())
        gate.create_beliefs(make_validation(claims=("claim",)))

        gate.handle_contradiction(
            make_validation(
                status=ValidationStatus.CONTRADICTION_DETECTED,
                claims=("claim",),
                evidence_ids=(2,),
                contradictions=("conflict",),
            )
        )

        (belief,) = gate.beliefs.values()
        assert belief.status == "revised"
        assert belief.revision_count == 1
        assert belief.confidence == pytest.approx(
            Config.INITIAL_CONFIDENCE - Config.CONFIDENCE_DECAY
        )
        assert list(gate.cache) == [unrelated.cache_key]

    def test_repeated_contradictions_invalidate_belief(self, gate, make_validation):
        gate.create_beliefs(make_validation(claims=("claim",)))
        contradiction = make_validation(
            status=ValidationStatus.CONTRADICTION_DETECTED,
            claims=("claim",),
            contradictions=("conflict",),
        )
        for _ in range(10):
            gate.handle_contradiction(contradiction)
        (belief,) = gate.beliefs.values()
        assert belief.status == "invalidated"
        assert belief.confidence == pytest.approx(Config.MIN_CONFIDENCE)

    def test_no_contradictions_is_noop(self, gate, make_plan, make_validation):
        gate.admit_to_cache(make_plan(), {1}, make_validation())
        gate.handle_contradiction(make_validation(contradictions=()))
        assert len(gate.cache) == 1


class TestPersistence:
    def test_round_trip(self, tmp_path, make_plan, make_validation):
        gate = MutationGate(tmp_path / "c.pkl", tmp_path / "b.pkl")
        plan = make_plan()
        gate.admit_to_cache(plan, {1, 2}, make_validation())
        gate.create_beliefs(make_validation())
        gate.persist()

        reloaded = MutationGate(tmp_path / "c.pkl", tmp_path / "b.pkl")
        assert reloaded.check_cache(plan) == frozenset({1, 2})
        assert len(reloaded.beliefs) == 1

    def test_corrupt_files_fall_back_to_empty(self, tmp_path):
        (tmp_path / "c.pkl").write_bytes(b"not a pickle")
        (tmp_path / "b.pkl").write_bytes(b"not a pickle")
        gate = MutationGate(tmp_path / "c.pkl", tmp_path / "b.pkl")
        assert gate.cache == {} and gate.beliefs == {}
