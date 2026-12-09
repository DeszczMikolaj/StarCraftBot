"""Agents: the common interface, reference agents, Model A (tabular Q-learning) and
Model B (DQN)."""

from scbot.agents.base import Agent
from scbot.agents.dqn import DQNAgent, DQNConfig
from scbot.agents.qlearning import QLearningConfig, StateDiscretizer, TabularQAgent
from scbot.agents.simple import RandomAgent, ScriptedAgent

__all__ = [
    "Agent",
    "DQNAgent",
    "DQNConfig",
    "QLearningConfig",
    "RandomAgent",
    "ScriptedAgent",
    "StateDiscretizer",
    "TabularQAgent",
]
