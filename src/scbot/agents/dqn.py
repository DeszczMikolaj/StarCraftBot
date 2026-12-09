"""Model B: Deep Q-Network (Double DQN) on the raw observation vector.

A small fully connected network estimates one value per macro action from the whole
observation vector, so similar states share what they learn (the tabular Model A
learns every bucket separately). The update is the Double DQN rule

    y = r + gamma^dt * Q_target(s', argmax_a' Q_online(s', a'))

where the argmax runs over the actions available in ``s'`` and ``dt`` is the game time
between the two decisions, measured in decision intervals (decision points are not
evenly spaced, see ``MacroBot``). The online network picks the next action and the
target network, a copy refreshed every thousand gradient steps by default, rates it;
this split reduces the overestimation of plain DQN. Transitions are stored in a replay
buffer and learned from in random mini-batches.

Two options, both off by default:

- ``dueling``: the network ends in two heads, a state value ``V(s)`` and per-action
  advantages ``A(s, a)``, combined as ``Q = V + A - mean(A)``. ``V`` learns from every
  transition, whichever action was taken, which helps when many actions are worth
  about the same.
- ``initial_q``: the output bias starts at this value, so an untrained network rates
  every action at about ``initial_q``. This is the counterpart of Model A's
  ``initial_q``. Above the typical values it makes untried actions look attractive,
  and it lowers the target for waiting (discounted over up to 7 intervals) below
  the target for acting (one interval).
"""

from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from scbot.agents.base import Agent
from scbot.env.actions import ACTION_NAMES, NUM_ACTIONS
from scbot.env.observation import FEATURE_NAMES, OBS_DIM

MODEL_FORMAT_VERSION = 2  # 2: trunk and head(s) as separate modules
# Gradient steps averaged in training_stats (about 7 games of transitions).
STATS_WINDOW = 1_000
REPLAY_FORMAT_VERSION = 1


@dataclass(frozen=True)
class DQNConfig:
    lr: float = 5e-4  # Adam learning rate
    gamma: float = 0.99  # discount factor per decision interval (1.43 s of game time)
    batch_size: int = 64  # transitions per gradient step
    buffer_size: int = 100_000  # replay buffer capacity (500 training games give about 70k)
    learning_starts: int = 1_000  # transitions collected before the first gradient step
    train_every: int = 1  # transitions between gradient steps
    target_update_every: int = 1_000  # gradient steps between copies to the target network
    grad_clip: float = 10.0  # maximum gradient norm
    hidden: tuple[int, ...] = (128, 128)  # sizes of the hidden layers
    dueling: bool = False  # separate state-value and advantage heads
    initial_q: float = 0.0  # value an untrained network gives every action
    epsilon_start: float = 1.0  # exploration rate in the first episode
    epsilon_end: float = 0.05  # exploration rate after the decay
    epsilon_decay_episodes: int = 150  # episodes over which epsilon falls linearly
    seed: int = 0

    def __post_init__(self) -> None:
        if self.batch_size < 1 or self.train_every < 1 or self.target_update_every < 1:
            raise ValueError("batch_size, train_every and target_update_every must be positive")
        if not self.batch_size <= self.learning_starts <= self.buffer_size:
            raise ValueError("expected batch_size <= learning_starts <= buffer_size")
        if not self.hidden or min(self.hidden) < 1:
            raise ValueError("hidden must list at least one positive layer size")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DQNConfig:
        data = dict(data)
        data["hidden"] = tuple(int(size) for size in data["hidden"])  # JSON stores a list
        return cls(**data)


class QNetwork(nn.Module):
    """Fully connected network: observation vector in, one value per macro action out.

    A trunk of hidden layers feeds either one head with the Q-values or, with
    ``dueling``, a state-value head and an advantage head (see the module docstring).
    """

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden: Sequence[int],
        *,
        dueling: bool = False,
        initial_q: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = obs_dim
        for size in hidden:
            layers += [nn.Linear(width, size), nn.ReLU()]
            width = size
        self.trunk = nn.Sequential(*layers)
        # Q-values, or the advantages when dueling.
        self.head = nn.Linear(width, n_actions)
        self.value_head: nn.Linear | None = nn.Linear(width, 1) if dueling else None
        # The bias that carries the starting level: V's in a dueling network, where the
        # mean advantage is subtracted, otherwise the Q head's.
        level_bias = self.head.bias if self.value_head is None else self.value_head.bias
        nn.init.constant_(level_bias, initial_q)
        if self.value_head is not None:
            nn.init.zeros_(self.head.bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        features: torch.Tensor = self.trunk(obs)
        out: torch.Tensor = self.head(features)
        if self.value_head is None:
            return out
        state_value: torch.Tensor = self.value_head(features)
        # Subtracting the mean makes the split into V and A unique.
        return state_value + out - out.mean(dim=1, keepdim=True)


@dataclass(frozen=True)
class Batch:
    """A mini-batch of transitions; row ``i`` of every array belongs to one transition."""

    obs: np.ndarray  # float32, (n, OBS_DIM)
    actions: np.ndarray  # int64, (n,)
    rewards: np.ndarray  # float32, (n,)
    next_obs: np.ndarray  # float32, (n, OBS_DIM)
    next_masks: np.ndarray  # bool, (n, NUM_ACTIONS)
    terminated: np.ndarray  # bool, (n,)
    intervals: np.ndarray  # float32, (n,), decision intervals between obs and next_obs


class ReplayBuffer:
    """Fixed-size ring buffer of transitions; the oldest is overwritten when it is full."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.obs = np.zeros((capacity, OBS_DIM), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_obs = np.zeros((capacity, OBS_DIM), dtype=np.float32)
        self.next_masks = np.zeros((capacity, NUM_ACTIONS), dtype=bool)
        self.terminated = np.zeros(capacity, dtype=bool)
        self.intervals = np.zeros(capacity, dtype=np.float32)
        self.position = 0  # where the next transition goes
        self.size = 0  # transitions stored

    def __len__(self) -> int:
        return self.size

    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        next_mask: np.ndarray,
        terminated: bool,
        intervals_elapsed: float,
    ) -> None:
        i = self.position
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.next_masks[i] = next_mask
        self.terminated[i] = terminated
        self.intervals[i] = intervals_elapsed
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, rng: np.random.Generator, n: int) -> Batch:
        """``n`` transitions drawn uniformly, with replacement."""
        if self.size == 0:
            raise ValueError("the replay buffer is empty")
        idx = rng.integers(0, self.size, size=n)
        return Batch(
            obs=self.obs[idx],
            actions=self.actions[idx],
            rewards=self.rewards[idx],
            next_obs=self.next_obs[idx],
            next_masks=self.next_masks[idx],
            terminated=self.terminated[idx],
            intervals=self.intervals[idx],
        )

    def save(self, path: str | Path) -> Path:
        """Write the stored transitions to a ``.npz`` file (no pickle)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "format": REPLAY_FORMAT_VERSION,
            "capacity": self.capacity,
            "position": self.position,
            "size": self.size,
            "feature_names": list(FEATURE_NAMES),
            "action_names": list(ACTION_NAMES),
        }
        n = self.size
        tmp_path = path.with_name(path.name + ".tmp")
        with tmp_path.open("wb") as file:
            np.savez_compressed(
                file,
                obs=self.obs[:n],
                actions=self.actions[:n],
                rewards=self.rewards[:n],
                next_obs=self.next_obs[:n],
                next_masks=self.next_masks[:n],
                terminated=self.terminated[:n],
                intervals=self.intervals[:n],
                meta=np.array(json.dumps(meta)),
            )
        tmp_path.replace(path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> ReplayBuffer:
        with np.load(Path(path), allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            _check_contract(meta, f"replay buffer {path}")
            buffer = cls(int(meta["capacity"]))
            n = int(meta["size"])
            buffer.obs[:n] = data["obs"]
            buffer.actions[:n] = data["actions"]
            buffer.rewards[:n] = data["rewards"]
            buffer.next_obs[:n] = data["next_obs"]
            buffer.next_masks[:n] = data["next_masks"]
            buffer.terminated[:n] = data["terminated"]
            buffer.intervals[:n] = data["intervals"]
        buffer.size = n
        buffer.position = int(meta["position"])
        return buffer


def masked_argmax(values: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Index of the best allowed action in every row of ``values``.

    A row whose mask allows nothing is treated as if every action were allowed. The
    environment never sends such a mask; this only keeps the result defined.
    """
    allowed = masks | ~masks.any(dim=1, keepdim=True)
    return values.masked_fill(~allowed, -math.inf).argmax(dim=1)


def td_targets(
    online_next: torch.Tensor,
    target_next: torch.Tensor,
    next_masks: torch.Tensor,
    rewards: torch.Tensor,
    terminated: torch.Tensor,
    intervals: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """Double DQN targets for a batch.

    ``online_next`` and ``target_next`` are the two networks' values of the next states.
    A game that ended (``terminated``) has no next value; one that was only truncated
    by the time limit keeps it.
    """
    best = masked_argmax(online_next, next_masks)
    next_values = target_next.gather(1, best.unsqueeze(1)).squeeze(1)
    # Steps differ in length, so the discount follows the game time that passed.
    discounts = torch.pow(gamma, intervals)
    return rewards + (~terminated).to(rewards.dtype) * discounts * next_values


def _mean(values: deque[float]) -> float:
    return sum(values) / len(values) if values else math.nan


def _check_contract(meta: dict[str, Any], what: str) -> None:
    """Refuse files made for a different observation vector or action list."""
    if tuple(meta["feature_names"]) != FEATURE_NAMES:
        raise ValueError(
            f"the {what} was made with different observation features: "
            f"{meta['feature_names']} vs current {list(FEATURE_NAMES)}"
        )
    if tuple(meta["action_names"]) != ACTION_NAMES:
        raise ValueError(
            f"the {what} was made with a different action set: "
            f"{meta['action_names']} vs current {list(ACTION_NAMES)}"
        )


class DQNAgent(Agent):
    """Epsilon-greedy agent backed by a Q-network trained with Double DQN."""

    name = "dqn"

    def __init__(self, config: DQNConfig | None = None) -> None:
        self.config = cfg = config or DQNConfig()
        # Seed the weight initialisation without touching the global torch RNG.
        with torch.random.fork_rng():
            torch.manual_seed(cfg.seed)
            self.online = self._network()
        self.target = self._network()
        self.target.load_state_dict(self.online.state_dict())
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=cfg.lr)
        self.buffer = ReplayBuffer(cfg.buffer_size)
        self.episodes = 0  # finished training episodes
        self.transitions = 0  # transitions observed
        self.grad_steps = 0  # gradient steps taken
        self._rng = np.random.default_rng(cfg.seed)
        self._recent_losses: deque[float] = deque(maxlen=STATS_WINDOW)
        self._recent_q: deque[float] = deque(maxlen=STATS_WINDOW)

    def _network(self) -> QNetwork:
        cfg = self.config
        return QNetwork(
            OBS_DIM, NUM_ACTIONS, cfg.hidden, dueling=cfg.dueling, initial_q=cfg.initial_q
        )

    # ------------------------------------------------------------------ acting

    @property
    def epsilon(self) -> float:
        """Exploration rate used right now."""
        return self.epsilon_at(self.episodes)

    def epsilon_at(self, finished_episodes: int) -> float:
        """Exploration rate after the given number of finished training episodes."""
        cfg = self.config
        progress = min(finished_episodes / max(cfg.epsilon_decay_episodes, 1), 1.0)
        return cfg.epsilon_start + progress * (cfg.epsilon_end - cfg.epsilon_start)

    def act(self, obs: np.ndarray, action_mask: np.ndarray, *, explore: bool) -> int:
        valid = np.flatnonzero(action_mask)
        if valid.size == 0:
            raise ValueError("the action mask allows no action")
        if explore and self._rng.random() < self.epsilon:
            return int(self._rng.choice(valid))
        values = self.q_values(obs)
        return int(valid[np.argmax(values[valid])])

    def q_values(self, obs: np.ndarray) -> np.ndarray:
        """The online network's value of every action in one state."""
        with torch.no_grad():
            values = self.online(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        result: np.ndarray = values.squeeze(0).numpy()
        return result

    # ------------------------------------------------------------------ learning

    def observe(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        next_action_mask: np.ndarray,
        terminated: bool,
        intervals_elapsed: float = 1.0,
    ) -> None:
        cfg = self.config
        self.buffer.add(
            obs, action, reward, next_obs, next_action_mask, terminated, intervals_elapsed
        )
        self.transitions += 1
        if len(self.buffer) >= cfg.learning_starts and self.transitions % cfg.train_every == 0:
            self._train_step()

    def _train_step(self) -> None:
        cfg = self.config
        batch = self.buffer.sample(self._rng, cfg.batch_size)
        obs = torch.from_numpy(batch.obs)
        actions = torch.from_numpy(batch.actions)
        next_obs = torch.from_numpy(batch.next_obs)

        q_taken = self.online(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            targets = td_targets(
                self.online(next_obs),
                self.target(next_obs),
                torch.from_numpy(batch.next_masks),
                torch.from_numpy(batch.rewards),
                torch.from_numpy(batch.terminated),
                torch.from_numpy(batch.intervals),
                cfg.gamma,
            )
        loss = functional.smooth_l1_loss(q_taken, targets)  # Huber loss

        self.optimizer.zero_grad()
        # Same as loss.backward(), which torch leaves unannotated.
        torch.autograd.backward(loss)
        nn.utils.clip_grad_norm_(self.online.parameters(), cfg.grad_clip)
        self.optimizer.step()

        self.grad_steps += 1
        if self.grad_steps % cfg.target_update_every == 0:
            self.target.load_state_dict(self.online.state_dict())
        self._recent_losses.append(float(loss.item()))
        self._recent_q.append(float(q_taken.detach().mean().item()))

    def end_episode(self) -> None:
        self.episodes += 1

    def training_stats(self) -> dict[str, float]:
        """Mean loss and Q-value of the taken actions over the last ``STATS_WINDOW``
        gradient steps, plus running totals.

        A moving window rather than "since the previous call": with parallel games,
        several episodes are often reported one right after another, with no gradient
        step in between. The means are NaN before the first gradient step.
        """
        return {
            "loss": _mean(self._recent_losses),
            "mean_q": _mean(self._recent_q),
            "grad_steps": float(self.grad_steps),
            "buffer_size": float(len(self.buffer)),
        }

    # ------------------------------------------------------------------ persistence

    def save(self, path: str | Path) -> Path:
        """Write networks, optimizer and counters to a ``.pt`` file (tensors and JSON only).

        The replay buffer is not included; save it with ``self.buffer.save`` to resume
        training later.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "format": MODEL_FORMAT_VERSION,
            "agent": self.name,
            "config": asdict(self.config),
            "feature_names": list(FEATURE_NAMES),
            "action_names": list(ACTION_NAMES),
            "episodes": self.episodes,
            "transitions": self.transitions,
            "grad_steps": self.grad_steps,
        }
        payload = {
            "meta": json.dumps(meta),
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }
        tmp_path = path.with_name(path.name + ".tmp")
        torch.save(payload, tmp_path)
        tmp_path.replace(path)  # never leave a half-written model behind
        return path

    @classmethod
    def load(cls, path: str | Path) -> DQNAgent:
        # weights_only=True: only tensors and plain containers, never arbitrary objects.
        payload = cast(
            dict[str, Any], torch.load(Path(path), map_location="cpu", weights_only=True)
        )
        meta = json.loads(str(payload["meta"]))
        if meta.get("format") != MODEL_FORMAT_VERSION:
            raise ValueError(f"unsupported DQN model format: {meta.get('format')!r}")
        _check_contract(meta, f"model {path}")
        agent = cls(DQNConfig.from_dict(meta["config"]))
        agent.online.load_state_dict(payload["online"])
        agent.target.load_state_dict(payload["target"])
        agent.optimizer.load_state_dict(payload["optimizer"])
        agent.episodes = int(meta["episodes"])
        agent.transitions = int(meta["transitions"])
        agent.grad_steps = int(meta["grad_steps"])
        return agent
