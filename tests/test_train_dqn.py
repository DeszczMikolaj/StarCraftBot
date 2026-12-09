"""The DQN training script and its use in evaluate, end to end, on scripted fake games
instead of StarCraft II."""

import argparse
import csv
import json
import sys
from pathlib import Path

import pytest
import torch

from scbot import evaluate, train_dqn
from scbot.agents.dqn import DQNAgent, ReplayBuffer
from scbot.cli_common import build_agent
from scbot.config import EnvConfig
from scbot.env.actions import ACTION_NAMES
from scbot.env.bridge import StepData
from scbot.env.observation import FEATURE_NAMES
from scbot.env.reward import REWARD_COMPONENTS
from scbot.run_logging import last_logged_episode
from test_agents_and_runner import FakeEnv

GAME_LENGTH = 5


class LoggableFakeEnv(FakeEnv):
    """FakeEnv whose ``info`` carries every field the training logs read."""

    def __init__(self, config: EnvConfig) -> None:
        super().__init__(length=GAME_LENGTH)

    def collect(self) -> StepData:
        step = super().collect()
        step.info["raw"] = {**dict.fromkeys(FEATURE_NAMES, 0.0), **step.info["raw"]}
        if "game_summary" in step.info:
            summary = step.info["game_summary"]
            summary["reward_totals"] = dict.fromkeys(REWARD_COMPONENTS, 0.0)
            summary["action_counts"] = dict.fromkeys(ACTION_NAMES, 0)
        return step

    def close(self) -> None:
        return None


def train(monkeypatch: pytest.MonkeyPatch, runs_dir: Path, *extra: str) -> None:
    monkeypatch.setattr(train_dqn, "SC2MacroEnv", LoggableFakeEnv)
    # The script limits torch threads for the whole process; keep the test process as it is.
    monkeypatch.setattr(torch, "set_num_threads", lambda threads: None)
    argv = [
        "train_dqn",
        "--runs-dir",
        str(runs_dir),
        "--run-name",
        "test",
        "--num-envs",
        "2",
        "--batch-size",
        "8",
        "--learning-starts",
        "8",
        "--buffer-size",
        "100",
        "--hidden",
        "16",
        "16",
        "--checkpoint-every",
        "2",
        "--replay-every",
        "0",
        "--no-tensorboard",
        *extra,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    train_dqn.main()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_training_writes_the_model_buffer_and_logs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    train(monkeypatch, tmp_path, "--episodes", "3", "--dueling", "--initial-q", "0.5")
    run_dir = tmp_path / "test"

    agent = DQNAgent.load(run_dir / "model.pt")
    assert agent.episodes == 3
    assert agent.config.hidden == (16, 16)
    assert agent.config.dueling and agent.config.initial_q == 0.5
    assert agent.online.value_head is not None
    assert len(ReplayBuffer.load(run_dir / "replay.npz")) == 3 * GAME_LENGTH
    assert (run_dir / "checkpoints" / "model_ep00002.pt").exists()
    assert (run_dir / "config.json").exists()

    episodes = read_csv(run_dir / "episodes.csv")
    assert [row["episode"] for row in episodes] == ["1", "2", "3"]
    assert all(row["q_states"] == "" for row in episodes)  # a tabular-only column
    stats = read_csv(run_dir / "agent_stats.csv")
    assert list(stats[0]) == ["episode", "loss", "mean_q", "grad_steps", "buffer_size"]
    assert float(stats[-1]["grad_steps"]) == agent.grad_steps > 0


def test_resume_continues_the_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    train(monkeypatch, tmp_path, "--episodes", "2")
    train(monkeypatch, tmp_path, "--episodes", "4", "--resume")
    run_dir = tmp_path / "test"

    assert last_logged_episode(run_dir) == 4
    assert DQNAgent.load(run_dir / "model.pt").episodes == 4
    assert len(ReplayBuffer.load(run_dir / "replay.npz")) == 4 * GAME_LENGTH


def test_refuses_to_overwrite_a_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    train(monkeypatch, tmp_path, "--episodes", "1")

    with pytest.raises(SystemExit, match="already exists"):
        train(monkeypatch, tmp_path, "--episodes", "2")


def test_rejects_inconsistent_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="invalid DQN settings"):
        train(monkeypatch, tmp_path, "--episodes", "1", "--learning-starts", "4")


def test_build_agent_loads_a_saved_network(tmp_path: Path) -> None:
    path = DQNAgent().save(tmp_path / "model.pt")

    agent = build_agent(argparse.Namespace(agent="dqn", model=str(path), seed=0))

    assert isinstance(agent, DQNAgent)
    with pytest.raises(SystemExit, match="requires --model"):
        build_agent(argparse.Namespace(agent="dqn", model=None, seed=0))


def test_evaluate_plays_a_trained_network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    train(monkeypatch, tmp_path, "--episodes", "2")
    out = tmp_path / "eval.json"
    monkeypatch.setattr(evaluate, "SC2MacroEnv", LoggableFakeEnv)
    argv = ["evaluate", "--agent", "dqn", "--model", str(tmp_path / "test" / "model.pt")]
    argv += ["--episodes", "3", "--num-envs", "2", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)

    evaluate.main()

    result = json.loads(out.read_text(encoding="utf-8"))
    assert (result["agent"], result["games"], result["wins"]) == ("dqn", 3, 3)
