"""Train Model B (DQN) against the built-in AI.

    python -m scbot.train_dqn --run-name dqn_baseline --episodes 500 --num-envs 12

Everything a run produces goes to ``runs/<run-name>/``: the network (``model.pt``), the
replay buffer (``replay.npz``, needed by ``--resume``), periodic checkpoints,
``episodes.csv``, the agent's own statistics (``agent_stats.csv``: loss, mean Q-value),
sampled game readings (``steps.jsonl``), TensorBoard logs and a few replays.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import deque
from dataclasses import asdict
from pathlib import Path

import torch

from scbot.agents.dqn import DQNAgent, DQNConfig, ReplayBuffer
from scbot.cli_common import add_env_arguments, env_config_from_args
from scbot.env.actions import NUM_ACTIONS
from scbot.env.observation import OBS_DIM
from scbot.env.sc2_env import SC2MacroEnv
from scbot.run_logging import RunLogger, episode_row, last_logged_episode
from scbot.runner import EpisodeSummary, StepRecord, run_episodes

WINRATE_WINDOW = 20


def parse_args() -> argparse.Namespace:
    defaults = DQNConfig()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-name", default="dqn_baseline", help="directory name under runs/")
    parser.add_argument("--runs-dir", default="runs", help="parent directory of all runs")
    parser.add_argument(
        "--episodes", type=int, default=200, help="total number of training games for the run"
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=1,
        help="games played at the same time, all training one network (default: %(default)s)",
    )
    parser.add_argument("--resume", action="store_true", help="continue an existing run")
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=2,
        help="CPU threads for the network; the games need the other cores (default: %(default)s)",
    )

    agent = parser.add_argument_group("DQN")
    agent.add_argument("--lr", type=float, default=defaults.lr, help="Adam learning rate")
    agent.add_argument("--gamma", type=float, default=defaults.gamma, help="discount factor")
    agent.add_argument("--batch-size", type=int, default=defaults.batch_size)
    agent.add_argument(
        "--buffer-size", type=int, default=defaults.buffer_size, help="replay buffer capacity"
    )
    agent.add_argument(
        "--learning-starts",
        type=int,
        default=defaults.learning_starts,
        help="transitions collected before the first gradient step",
    )
    agent.add_argument(
        "--train-every",
        type=int,
        default=defaults.train_every,
        help="transitions between gradient steps",
    )
    agent.add_argument(
        "--target-update-every",
        type=int,
        default=defaults.target_update_every,
        help="gradient steps between copies to the target network",
    )
    agent.add_argument("--grad-clip", type=float, default=defaults.grad_clip)
    agent.add_argument(
        "--hidden",
        type=int,
        nargs="+",
        default=list(defaults.hidden),
        help="hidden layer sizes (default: %(default)s)",
    )
    agent.add_argument(
        "--dueling",
        action="store_true",
        help="split the network's output into a state value and per-action advantages",
    )
    agent.add_argument(
        "--initial-q",
        type=float,
        default=defaults.initial_q,
        help="value an untrained network gives every action (default: %(default)s)",
    )
    agent.add_argument("--epsilon-start", type=float, default=defaults.epsilon_start)
    agent.add_argument("--epsilon-end", type=float, default=defaults.epsilon_end)
    agent.add_argument(
        "--epsilon-decay-episodes",
        type=int,
        default=defaults.epsilon_decay_episodes,
        help="episodes over which epsilon falls linearly from start to end",
    )

    output = parser.add_argument_group("output")
    output.add_argument(
        "--checkpoint-every",
        type=int,
        default=25,
        help="episodes between numbered checkpoints and replay buffer saves",
    )
    output.add_argument(
        "--replay-every", type=int, default=50, help="save a replay every N episodes (0: never)"
    )
    output.add_argument(
        "--log-steps-every",
        type=int,
        default=10,
        help="store the raw game readings of every N-th decision in steps.jsonl (0: never)",
    )
    output.add_argument("--no-tensorboard", action="store_true")
    add_env_arguments(parser)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> DQNConfig:
    try:
        return DQNConfig(
            lr=args.lr,
            gamma=args.gamma,
            batch_size=args.batch_size,
            buffer_size=args.buffer_size,
            learning_starts=args.learning_starts,
            train_every=args.train_every,
            target_update_every=args.target_update_every,
            grad_clip=args.grad_clip,
            hidden=tuple(args.hidden),
            dueling=args.dueling,
            initial_q=args.initial_q,
            epsilon_start=args.epsilon_start,
            epsilon_end=args.epsilon_end,
            epsilon_decay_episodes=args.epsilon_decay_episodes,
            seed=args.seed,
        )
    except ValueError as error:
        raise SystemExit(f"invalid DQN settings: {error}") from error


def main() -> None:
    args = parse_args()
    if args.num_envs < 1:
        raise SystemExit("--num-envs must be at least 1")
    if args.torch_threads < 1:
        raise SystemExit("--torch-threads must be at least 1")
    torch.set_num_threads(args.torch_threads)
    env_config = env_config_from_args(args)
    run_dir = Path(args.runs_dir) / args.run_name
    model_path = run_dir / "model.pt"
    replay_buffer_path = run_dir / "replay.npz"

    if args.resume:
        if not model_path.exists():
            raise SystemExit(f"nothing to resume: {model_path} does not exist")
        agent = DQNAgent.load(model_path)
        if replay_buffer_path.exists():
            agent.buffer = ReplayBuffer.load(replay_buffer_path)
        else:
            print(f"warning: {replay_buffer_path} does not exist, the replay buffer starts empty")
        print(
            f"resumed {model_path}: {agent.episodes} episodes, {agent.grad_steps} gradient "
            f"steps, {len(agent.buffer)} transitions in the replay buffer"
        )
    else:
        if model_path.exists():
            raise SystemExit(
                f"{model_path} already exists. Use --resume to continue it "
                "or pick another --run-name."
            )
        agent = DQNAgent(config_from_args(args))

    first_episode = last_logged_episode(run_dir) + 1
    remaining = args.episodes - first_episode + 1
    if remaining <= 0:
        raise SystemExit(f"the run already has {first_episode - 1} episodes; raise --episodes")

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "env": env_config.to_dict(),
                "agent": asdict(agent.config),
                "obs_dim": OBS_DIM,
                "num_actions": NUM_ACTIONS,
                "parameters": sum(p.numel() for p in agent.online.parameters()),
                "num_envs": args.num_envs,
                "torch_threads": args.torch_threads,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"run: {run_dir} | map={env_config.map_name} opponent={env_config.difficulty} | "
        f"network: {OBS_DIM} -> {' -> '.join(map(str, agent.config.hidden))} -> {NUM_ACTIONS}"
        f"{' (dueling)' if agent.config.dueling else ''}, "
        f"initial Q {agent.config.initial_q:g} | "
        f"decision interval {env_config.seconds_per_interval:.2f} s of game time | "
        f"{args.num_envs} game(s) in parallel",
        flush=True,
    )

    logger = RunLogger(run_dir, tensorboard=not args.no_tensorboard)
    recent_wins: deque[bool] = deque(maxlen=WINRATE_WINDOW)

    def replay_path(episode: int) -> str | None:
        if args.replay_every and episode % args.replay_every == 0:
            return str(run_dir / "replays" / f"ep{episode:05d}.SC2Replay")
        return None

    def on_step(episode: int, record: StepRecord) -> None:
        if args.log_steps_every and record.decision % args.log_steps_every == 0:
            logger.log_step(episode, record)

    def save_all() -> None:
        agent.save(model_path)
        agent.buffer.save(replay_buffer_path)

    def on_episode(episode: int, summary: EpisodeSummary) -> None:
        epsilon = agent.epsilon_at(episode - 1)
        stats = agent.training_stats()
        logger.log_episode(episode_row(episode, summary, epsilon))
        logger.log_agent_stats(episode, stats)
        recent_wins.append(summary["result"] == "Victory")
        loss = "-" if math.isnan(stats["loss"]) else f"{stats['loss']:.4f}"
        mean_q = "-" if math.isnan(stats["mean_q"]) else f"{stats['mean_q']:+.3f}"
        print(
            f"ep {episode:4d}/{args.episodes} {summary['result']:<7} "
            f"return={summary['return']:+.3f} eps={epsilon:.2f} "
            f"game={summary['game_minutes']:4.1f}min wall={summary['wall_seconds']:4.0f}s "
            f"marines={summary['marines_trained']:3d} loss={loss} q={mean_q} "
            f"buffer={len(agent.buffer):6d} "
            f"win{len(recent_wins)}={sum(recent_wins) / len(recent_wins):.0%}",
            flush=True,
        )
        # The network is small, so it is saved after every game. The replay buffer is
        # tens of megabytes and only saved with checkpoints; after a crash, --resume
        # continues with a slightly older buffer.
        agent.save(model_path)
        if args.checkpoint_every and episode % args.checkpoint_every == 0:
            agent.save(run_dir / "checkpoints" / f"model_ep{episode:05d}.pt")
            agent.buffer.save(replay_buffer_path)

    envs = [SC2MacroEnv(env_config) for _ in range(min(args.num_envs, remaining))]
    try:
        run_episodes(
            envs,
            agent,
            remaining,
            explore=True,
            learn=True,
            seed=args.seed,
            first_episode=first_episode,
            replay_path=replay_path,
            on_step=on_step,
            on_episode=on_episode,
        )
        save_all()
    except KeyboardInterrupt:
        save_all()
        print("\ninterrupted: the model and the replay buffer were saved, continue with --resume")
    finally:
        for env in envs:
            env.close()
        logger.close()

    print(
        f"done: {agent.episodes} episodes finished, {agent.grad_steps} gradient steps, "
        f"model: {model_path}"
    )


if __name__ == "__main__":
    main()
