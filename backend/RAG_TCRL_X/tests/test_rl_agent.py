import numpy as np
import pytest

from config import Config
from core.contracts.decision import ActionType, Decision
from modules.rl.rl_agent import RLAgent


@pytest.fixture
def agent(tmp_path):
    return RLAgent(model_path=tmp_path / "rl.pt")


def test_uses_cpu_when_forced(agent):
    assert agent.device.type == "cpu"


def test_select_action_greedy_returns_decision(agent):
    state = np.zeros(agent.state_dim)
    d = agent.select_action(state, epsilon_greedy=False)
    assert isinstance(d, Decision)
    assert isinstance(d.action, ActionType)
    assert 0.0 <= d.confidence <= 1.0
    assert d.state_features == tuple(state.tolist())


def test_select_action_is_deterministic_without_exploration(agent):
    state = np.linspace(0, 1, agent.state_dim)
    actions = {agent.select_action(state, epsilon_greedy=False).action for _ in range(5)}
    assert len(actions) == 1


def test_select_action_explores_with_full_epsilon(agent):
    agent.epsilon = 1.0
    d = agent.select_action(np.zeros(agent.state_dim))
    assert d.confidence == 1.0


def test_make_decisions_returns_bool_flags(agent):
    decisions = agent.make_decisions(np.zeros(agent.state_dim))
    assert set(decisions) == {"use_cache", "use_ann", "expand_topics", "refuse"}
    assert all(isinstance(bool(v), bool) for v in decisions.values())


class TestComputeReward:
    def test_correct_and_free(self, agent):
        assert agent.compute_reward(True, 0.0, 0.0, False) == pytest.approx(
            Config.RL_ALPHA_CORRECT
        )

    def test_wrong_and_hallucinated(self, agent):
        assert agent.compute_reward(False, 0.0, 0.0, True) == pytest.approx(
            -Config.RL_ALPHA_CORRECT - Config.RL_DELTA_HALLUCINATION
        )

    def test_latency_and_memory_penalties(self, agent):
        expected = (
            Config.RL_ALPHA_CORRECT
            - Config.RL_BETA_LATENCY * 2.0
            - Config.RL_GAMMA_MEMORY * 1.0
        )
        assert agent.compute_reward(True, 2000.0, 1024.0, False) == pytest.approx(
            expected
        )

    def test_reward_is_clipped(self, agent):
        assert agent.compute_reward(False, 1e9, 0.0, True) == -Config.RL_REWARD_CLIP


class TestStateFeatures:
    def test_defaults(self, agent):
        f = agent.extract_state_features({})
        assert f.shape == (agent.state_dim,)
        assert f[3] == 0.5 and f[8] == 0.5
        assert f[0] == 0.0

    def test_normalised_values_are_clipped(self, agent):
        f = agent.extract_state_features(
            {
                "avg_latency_ms": 5000,
                "memory_mb": 4096,
                "query_length": 500,
                "available_chunks": 10**6,
                "time_since_last_query_s": 10**6,
            }
        )
        assert f[1] == f[2] == f[4] == f[5] == f[9] == 1.0

    def test_passthrough_values(self, agent):
        f = agent.extract_state_features(
            {"cache_hit_rate": 0.25, "last_evidence_score": 0.6, "query_length": 50}
        )
        assert f[0] == 0.25 and f[6] == 0.6 and f[4] == 0.5


class TestTraining:
    def test_train_step_needs_full_batch(self, agent):
        assert agent.train_step(batch_size=4) is None

    def test_train_step_returns_loss(self, agent):
        rng = np.random.default_rng(0)
        for _ in range(8):
            agent.store_experience(
                rng.random(agent.state_dim), 1, 1.0, rng.random(agent.state_dim), False
            )
        loss = agent.train_step(batch_size=8)
        assert isinstance(loss, float) and loss >= 0.0

    def test_replay_buffer_is_bounded(self, agent):
        agent.max_buffer_size = 3
        for i in range(5):
            agent.store_experience(np.zeros(10), i % 4, float(i), np.zeros(10), False)
        assert len(agent.replay_buffer) == 3
        assert [exp[2] for exp in agent.replay_buffer] == [2.0, 3.0, 4.0]


def test_save_and_load_round_trip(tmp_path):
    path = tmp_path / "rl.pt"
    agent = RLAgent(model_path=path)
    agent.epsilon = 0.42
    agent.episode_count = 7
    agent.save_model()
    assert path.exists()

    reloaded = RLAgent(model_path=path)
    assert reloaded.epsilon == 0.42
    assert reloaded.episode_count == 7
    state = np.linspace(0, 1, agent.state_dim)
    assert (
        reloaded.select_action(state, False).action
        == agent.select_action(state, False).action
    )


def test_corrupt_model_falls_back_to_fresh(tmp_path):
    path = tmp_path / "rl.pt"
    path.write_bytes(b"garbage")
    agent = RLAgent(model_path=path)
    assert agent.episode_count == 0
