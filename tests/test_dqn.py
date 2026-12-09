from pathlib import Path

import numpy as np
import pytest
import torch

from scbot.agents.dqn import (
    DQNAgent,
    DQNConfig,
    ReplayBuffer,
    masked_argmax,
    td_targets,
)
from scbot.env.actions import ACTION_NAMES, NUM_ACTIONS, MacroAction
from scbot.env.observation import FEATURE_NAMES, OBS_DIM, to_vector
from scbot.runner import run_episodes
from test_agents_and_runner import FakeEnv

ALL_ACTIONS = np.ones(NUM_ACTIONS, dtype=bool)


def observation(**overrides: float) -> np.ndarray:
    raw = dict.fromkeys(FEATURE_NAMES, 0.0)
    raw.update(overrides)
    return to_vector(raw)


def only(*actions: MacroAction) -> np.ndarray:
    mask = np.zeros(NUM_ACTIONS, dtype=bool)
    mask[list(actions)] = True
    return mask


def set_constant_outputs(agent: DQNAgent, values: list[float]) -> None:
    """Make the online network return ``values`` for every observation."""
    head = agent.online.head
    with torch.no_grad():
        head.weight.zero_()
        head.bias.copy_(torch.tensor(values))


def small_config(
    *,
    gamma: float = 0.99,
    batch_size: int = 32,
    learning_starts: int = 32,
    target_update_every: int = 50,
    seed: int = 1,
    dueling: bool = False,
) -> DQNConfig:
    """A configuration that learns within a unit test's budget, always exploring."""
    return DQNConfig(
        lr=1e-2,
        gamma=gamma,
        batch_size=batch_size,
        buffer_size=5_000,
        learning_starts=learning_starts,
        target_update_every=target_update_every,
        hidden=(32,),
        epsilon_start=1.0,
        epsilon_end=1.0,
        seed=seed,
        dueling=dueling,
    )


# ---------------------------------------------------------------- acting


def test_greedy_choice_skips_unavailable_actions() -> None:
    agent = DQNAgent()
    values = [0.0] * NUM_ACTIONS
    values[MacroAction.EXPAND] = 5.0  # best overall, but not available
    values[MacroAction.TRAIN_MARINE] = 3.0
    set_constant_outputs(agent, values)

    action = agent.act(
        observation(), only(MacroAction.NO_OP, MacroAction.TRAIN_MARINE), explore=False
    )

    assert action == MacroAction.TRAIN_MARINE


def test_exploration_only_picks_available_actions() -> None:
    agent = DQNAgent(DQNConfig(epsilon_start=1.0, epsilon_end=1.0))
    mask = only(MacroAction.NO_OP, MacroAction.BUILD_SUPPLY_DEPOT)

    chosen = {agent.act(observation(), mask, explore=True) for _ in range(200)}

    assert chosen == {MacroAction.NO_OP, MacroAction.BUILD_SUPPLY_DEPOT}


def test_an_empty_action_mask_is_an_error() -> None:
    with pytest.raises(ValueError, match="allows no action"):
        DQNAgent().act(observation(), np.zeros(NUM_ACTIONS, dtype=bool), explore=False)


def test_epsilon_decays_linearly_per_finished_episode() -> None:
    agent = DQNAgent(DQNConfig(epsilon_start=1.0, epsilon_end=0.1, epsilon_decay_episodes=10))

    assert agent.epsilon == pytest.approx(1.0)
    for _ in range(5):
        agent.end_episode()
    assert agent.epsilon == pytest.approx(0.55)
    for _ in range(20):
        agent.end_episode()
    assert agent.epsilon == pytest.approx(0.1)


@pytest.mark.parametrize("dueling", [False, True])
def test_untrained_network_values_every_action_at_about_initial_q(dueling: bool) -> None:
    agent = DQNAgent(DQNConfig(dueling=dueling, initial_q=0.5))

    for obs in (observation(), observation(minerals=400, workers=30, marines=20)):
        values = agent.q_values(obs)
        assert values.mean() == pytest.approx(0.5, abs=0.1)
        assert np.ptp(values) < 0.5  # only the random initial weights spread them


def test_dueling_network_combines_value_and_advantages() -> None:
    agent = DQNAgent(DQNConfig(dueling=True))
    advantages = [float(i) for i in range(NUM_ACTIONS)]
    set_constant_outputs(agent, advantages)  # the head holds the advantages
    value_head = agent.online.value_head
    assert value_head is not None
    with torch.no_grad():
        value_head.weight.zero_()
        value_head.bias.fill_(2.0)

    values = agent.q_values(observation())

    mean_advantage = sum(advantages) / NUM_ACTIONS
    np.testing.assert_allclose(values, [2.0 + a - mean_advantage for a in advantages], rtol=1e-6)


def test_same_seed_gives_the_same_network() -> None:
    obs = observation(minerals=300, workers=20)

    first, second = DQNAgent(DQNConfig(seed=3)), DQNAgent(DQNConfig(seed=3))

    np.testing.assert_array_equal(first.q_values(obs), second.q_values(obs))
    assert not np.array_equal(first.q_values(obs), DQNAgent(DQNConfig(seed=4)).q_values(obs))


# ---------------------------------------------------------------- targets


def test_masked_argmax_ignores_masked_actions_and_tolerates_an_empty_mask() -> None:
    values = torch.tensor([[1.0, 5.0, 3.0], [1.0, 5.0, 3.0]])
    masks = torch.tensor([[True, False, True], [False, False, False]])

    assert masked_argmax(values, masks).tolist() == [2, 1]


def test_td_targets_discount_by_elapsed_intervals_and_stop_at_the_end_of_a_game() -> None:
    online_next = torch.tensor([[1.0, 5.0, 3.0], [1.0, 5.0, 3.0], [1.0, 5.0, 3.0]])
    target_next = torch.tensor([[10.0, 20.0, 30.0], [10.0, 20.0, 30.0], [10.0, 20.0, 30.0]])
    masks = torch.tensor([[True, False, True], [True, True, True], [True, True, True]])
    rewards = torch.tensor([0.5, 0.5, 1.0])
    # Row 2 is the last step of a game that was won; rows 0 and 1 continue (or were
    # only truncated by the time limit, which looks the same here).
    terminated = torch.tensor([False, False, True])
    intervals = torch.tensor([2.0, 1.0, 1.0])

    targets = td_targets(online_next, target_next, masks, rewards, terminated, intervals, 0.9)

    expected = [
        0.5 + 0.9**2 * 30.0,  # action 1 is masked out, so the online argmax is action 2
        0.5 + 0.9 * 20.0,  # online argmax is action 1, valued by the target network
        1.0,  # no next value after a finished game
    ]
    assert targets.tolist() == pytest.approx(expected)


def test_td_targets_take_the_action_from_the_online_network() -> None:
    """Double DQN: the online network chooses, the target network rates the choice."""
    targets = td_targets(
        online_next=torch.tensor([[3.0, 1.0]]),
        target_next=torch.tensor([[1.0, 9.0]]),
        next_masks=torch.tensor([[True, True]]),
        rewards=torch.tensor([0.0]),
        terminated=torch.tensor([False]),
        intervals=torch.tensor([1.0]),
        gamma=1.0,
    )

    assert targets.tolist() == pytest.approx([1.0])  # not 9.0, the target network's maximum


# ---------------------------------------------------------------- learning


@pytest.mark.parametrize("dueling", [False, True])
def test_learns_the_better_action_on_a_two_step_task(dueling: bool) -> None:
    """Reward arrives only after the second step, so it must propagate back."""
    agent = DQNAgent(small_config(gamma=0.9, dueling=dueling))
    start, middle, end = observation(minerals=0), observation(minerals=120), observation()
    mask = only(MacroAction.NO_OP, MacroAction.TRAIN_MARINE)

    for _ in range(400):
        first = agent.act(start, mask, explore=True)
        if first == MacroAction.TRAIN_MARINE:
            agent.observe(start, first, 0.0, middle, mask, terminated=False)
            second = agent.act(middle, mask, explore=True)
            reward = 1.0 if second == MacroAction.TRAIN_MARINE else 0.0
            agent.observe(middle, second, reward, end, mask, terminated=True)
        else:
            agent.observe(start, first, 0.0, end, mask, terminated=True)
        agent.end_episode()

    assert agent.act(start, mask, explore=False) == MacroAction.TRAIN_MARINE
    assert agent.act(middle, mask, explore=False) == MacroAction.TRAIN_MARINE
    assert agent.q_values(start)[MacroAction.TRAIN_MARINE] == pytest.approx(0.9, abs=0.05)
    assert agent.grad_steps > 0


def test_training_waits_for_enough_transitions() -> None:
    agent = DQNAgent(small_config(learning_starts=40))
    obs = observation()

    for _ in range(39):
        agent.observe(obs, MacroAction.NO_OP, 0.0, obs, ALL_ACTIONS, terminated=False)
    assert agent.grad_steps == 0
    agent.observe(obs, MacroAction.NO_OP, 0.0, obs, ALL_ACTIONS, terminated=False)
    assert agent.grad_steps == 1

    stats = agent.training_stats()
    assert stats["grad_steps"] == 1.0 and stats["buffer_size"] == 40.0
    assert np.isfinite(stats["loss"]) and np.isfinite(stats["mean_q"])
    # A moving window: asking again without new gradient steps gives the same values.
    assert agent.training_stats() == stats


def test_training_stats_are_undefined_before_the_first_gradient_step() -> None:
    stats = DQNAgent().training_stats()

    assert np.isnan(stats["loss"]) and np.isnan(stats["mean_q"])
    assert stats["grad_steps"] == 0.0


def test_target_network_is_refreshed_on_schedule() -> None:
    agent = DQNAgent(small_config(learning_starts=32, target_update_every=3))
    rng = np.random.default_rng(0)

    def target_weights() -> list[torch.Tensor]:
        return [p.detach().clone() for p in agent.target.parameters()]

    def feed(n: int) -> None:
        for _ in range(n):
            obs = rng.random(OBS_DIM).astype(np.float32)
            agent.observe(obs, int(rng.integers(NUM_ACTIONS)), 1.0, obs, ALL_ACTIONS, False)

    before = target_weights()
    feed(33)  # gradient steps 1 and 2
    assert all(torch.equal(a, b) for a, b in zip(before, target_weights(), strict=True))
    feed(1)  # gradient step 3: copy
    online = [p.detach() for p in agent.online.parameters()]
    assert all(torch.equal(a, b) for a, b in zip(online, target_weights(), strict=True))


def test_config_rejects_inconsistent_sizes() -> None:
    with pytest.raises(ValueError):
        DQNConfig(batch_size=64, learning_starts=32)
    with pytest.raises(ValueError):
        DQNConfig(learning_starts=2_000, buffer_size=1_000)
    with pytest.raises(ValueError):
        DQNConfig(hidden=())


def test_trains_through_the_episode_loop() -> None:
    agent = DQNAgent(small_config(batch_size=8, learning_starts=8))

    run_episodes([FakeEnv(length=3), FakeEnv(length=3)], agent, 4, explore=True, learn=True, seed=0)

    assert agent.episodes == 4
    assert len(agent.buffer) == 12  # 4 games of 3 transitions
    assert agent.grad_steps == 12 - 8 + 1
    assert agent.buffer.terminated[:12].sum() == 4
    np.testing.assert_array_equal(agent.buffer.intervals[:12], 2.0)


# ---------------------------------------------------------------- replay buffer


def test_replay_buffer_overwrites_the_oldest_transition() -> None:
    buffer = ReplayBuffer(capacity=3)
    for i in range(5):
        buffer.add(observation(minerals=i), i, float(i), observation(), ALL_ACTIONS, False, 1.0)

    assert len(buffer) == 3
    assert sorted(buffer.actions.tolist()) == [2, 3, 4]
    batch = buffer.sample(np.random.default_rng(0), 50)
    assert set(batch.actions.tolist()) == {2, 3, 4}
    np.testing.assert_array_equal(batch.rewards, batch.actions.astype(np.float32))


def test_replay_buffer_is_restored_exactly(tmp_path: Path) -> None:
    buffer = ReplayBuffer(capacity=4)
    for i in range(6):
        mask = only(MacroAction.NO_OP, MacroAction(i % NUM_ACTIONS))
        buffer.add(observation(marines=i), i, -float(i), observation(), mask, i == 5, 1.5)

    restored = ReplayBuffer.load(buffer.save(tmp_path / "replay.npz"))

    assert (restored.capacity, restored.size, restored.position) == (4, 4, 2)
    for name in ("obs", "actions", "rewards", "next_obs", "next_masks", "terminated", "intervals"):
        np.testing.assert_array_equal(getattr(restored, name), getattr(buffer, name))


# ---------------------------------------------------------------- persistence


@pytest.mark.parametrize("dueling", [False, True])
def test_saved_model_is_restored_exactly(tmp_path: Path, dueling: bool) -> None:
    agent = DQNAgent(small_config(seed=7, dueling=dueling))
    rng = np.random.default_rng(0)
    for _ in range(60):
        obs = rng.random(OBS_DIM).astype(np.float32)
        agent.observe(
            obs, int(rng.integers(NUM_ACTIONS)), float(rng.normal()), obs, ALL_ACTIONS, False
        )
    agent.end_episode()

    restored = DQNAgent.load(agent.save(tmp_path / "model.pt"))

    assert restored.config == agent.config
    assert (restored.episodes, restored.transitions, restored.grad_steps) == (1, 60, 29)
    for obs in rng.random((5, OBS_DIM)).astype(np.float32):
        np.testing.assert_array_equal(restored.q_values(obs), agent.q_values(obs))
    for a, b in zip(restored.target.parameters(), agent.target.parameters(), strict=True):
        assert torch.equal(a, b)
    assert (
        restored.optimizer.state_dict()["state"].keys()
        == agent.optimizer.state_dict()["state"].keys()
    )


def test_load_refuses_a_model_made_for_other_actions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = DQNAgent().save(tmp_path / "model.pt")
    monkeypatch.setattr("scbot.agents.dqn.ACTION_NAMES", (*ACTION_NAMES, "BUILD_REFINERY"))

    with pytest.raises(ValueError, match="different action set"):
        DQNAgent.load(path)


def test_load_refuses_a_model_made_for_other_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = DQNAgent().save(tmp_path / "model.pt")
    monkeypatch.setattr("scbot.agents.dqn.FEATURE_NAMES", (*FEATURE_NAMES, "gas_workers"))

    with pytest.raises(ValueError, match="different observation features"):
        DQNAgent.load(path)
