from types import SimpleNamespace

import pytest

from core.contracts.intent import IntentType
from core.contracts.phase_a_decision import PhaseADecision
from core.errors.refusal_reason import RefusalReason
from modules.generation.generator_adaptor import GeneratorAdaptor
from modules.intent.heuristic_intent_classifier import HeuristicIntentClassifier
from modules.memory_gate.mutation_gate import MutationGate
from modules.planning.retrival_planner import RetrievalPlanner
from modules.rl.rl_agent import RLAgent
from modules.validation.validator import Validator
from orchestration.phase_a_orchestrator import PhaseAOrchestrator
from orchestration.pipeline import Pipeline

PARIS = "Paris is the capital of France"


class StubPhaseA:
    def __init__(self, decision):
        self.decision = decision
        self.calls = 0

    def orchestrate(self, query, context):
        self.calls += 1
        return self.decision


class StubRetrievalEngine:
    def __init__(self, make_chunk, make_result, texts):
        self.chunks = {
            i: SimpleNamespace(text=t, source_doc="doc.txt") for i, t in enumerate(texts)
        }
        self._result = make_result(
            [make_chunk(chunk_id=i, text=t) for i, t in enumerate(texts)]
        )
        self.calls = 0

    def retrieve(self, query, plan):
        self.calls += 1
        return self._result


@pytest.fixture
def build_pipeline(
    tmp_path, fake_embedder, make_intent, make_plan, make_chunk, make_result
):
    def _build(texts=(PARIS,), should_proceed=True, refusal_reason=None):
        decision = PhaseADecision(
            intent=make_intent(),
            plan=make_plan(),
            should_proceed=should_proceed,
            refusal_reason=refusal_reason,
        )
        rl_agent = RLAgent(model_path=tmp_path / "rl.pt")
        return Pipeline(
            phase_a_orchestrator=StubPhaseA(decision),
            retrieval_engine=StubRetrievalEngine(make_chunk, make_result, list(texts)),
            validator=Validator(embedding_engine=fake_embedder),
            generator=GeneratorAdaptor(),
            mutation_gate=MutationGate(tmp_path / "cache.pkl", tmp_path / "beliefs.pkl"),
            rl_agent=rl_agent,
        )

    return _build


class TestPipeline:
    def test_successful_query(self, build_pipeline):
        pipeline = build_pipeline()
        response = pipeline.process("What is the capital of France?")
        assert response["status"] == "success", response
        assert PARIS in response["answer"]
        assert response["evidence_score"] == 1.0
        assert response["num_chunks"] == 1
        assert response["from_cache"] is False
        assert response["latency_ms"] >= 0

    def test_repeated_query_hits_cache(self, build_pipeline):
        pipeline = build_pipeline()
        pipeline.process("What is the capital of France?")
        second = pipeline.process("What is the capital of France?")
        assert second["status"] == "success"
        assert second["from_cache"] is True
        assert pipeline.retrieval_engine.calls == 1
        assert pipeline.cache_hits == 1

    def test_phase_a_refusal(self, build_pipeline):
        pipeline = build_pipeline(should_proceed=False, refusal_reason="unclear")
        response = pipeline.process("What is the capital of France?")
        assert response == {**response, "status": "refused", "reason": "unclear"}
        assert pipeline.refusals == 1
        assert pipeline.retrieval_engine.calls == 0

    def test_no_chunks_refusal(self, build_pipeline):
        pipeline = build_pipeline(texts=())
        response = pipeline.process("What is the capital of France?")
        assert response["status"] == "refused"
        assert response["reason"] == RefusalReason.NO_RELEVANT_DATA.to_message()

    def test_validation_refusal(self, build_pipeline):
        pipeline = build_pipeline(texts=("Bananas grow on large tropical plants",))
        response = pipeline.process("What is the capital of France?")
        assert response["status"] == "refused"
        assert response["evidence_score"] == 0.0
        assert pipeline.mutation_gate.cache == {}

    def test_empty_query_returns_error(self, build_pipeline):
        response = build_pipeline().process("   ")
        assert response["status"] == "error"
        assert "empty" in response["error"]

    def test_context_reflects_stats(self, build_pipeline):
        pipeline = build_pipeline()
        pipeline.query_count, pipeline.cache_hits, pipeline.refusals = 4, 1, 2
        ctx = pipeline._build_context()
        assert ctx["cache_hit_rate"] == 0.25
        assert ctx["refusal_rate"] == 0.5

    def test_shutdown_persists_state(self, build_pipeline, tmp_path):
        pipeline = build_pipeline()
        pipeline.process("What is the capital of France?")
        pipeline.shutdown()
        assert (tmp_path / "cache.pkl").exists()
        assert (tmp_path / "beliefs.pkl").exists()
        assert (tmp_path / "rl.pt").exists()


class TestPhaseAOrchestrator:
    def test_produces_plan_from_real_components(self, tmp_path, make_query):
        orchestrator = PhaseAOrchestrator(
            intent_classifier=HeuristicIntentClassifier(),
            retrieval_planner=RetrievalPlanner(num_topics=10),
            rl_agent=RLAgent(model_path=tmp_path / "rl.pt"),
        )
        decision = orchestrator.orchestrate(
            make_query("Compare Python versus Java"), {}
        )
        assert decision.should_proceed
        assert decision.intent.intent_type is IntentType.COMPARATIVE
        assert decision.plan.max_chunks > 0
        assert decision.plan.topic_ids
