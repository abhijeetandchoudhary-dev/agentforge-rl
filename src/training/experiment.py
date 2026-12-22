"""Unified M.Tech RL experiment runner, generalization evaluator, and live trajectory simulator."""

from __future__ import annotations

import csv
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import gymnasium as gym
import numpy as np

from src.agents.dqn import DoubleDQNAgent, DQNAgent
from src.agents.q_learning import QLearningAgent
from src.agents.random_agent import RandomAgent
from src.agents.sarsa import SARSAAgent
from src.envs.make_env import (
    SUPPORTED_ENVS,
    StateDiscretizer,
    apply_generalization_perturbation,
    encode_neural_obs,
    make_env,
    shape_reward,
    state_dim_for_neural,
)
from src.evaluation.metrics import episodes_to_solve, moving_average, success_rate, summarize_rewards
from src.utils.plotting import plot_losses, plot_rewards, plot_success_rate
from src.utils.seeding import set_seed

ALGORITHMS = {
    "q_learning": "Tabular Q-Learning",
    "sarsa": "Tabular SARSA (On-Policy)",
    "dqn": "Deep Q-Network (DQN)",
    "double_dqn": "Double DQN (van Hasselt)",
    "random": "Random Baseline",
}


@dataclass
class ExperimentConfig:
    env_id: str = "FrozenLake-v1"
    algorithm: str = "q_learning"
    exploration: str = "epsilon_greedy"
    reward_shaping: str = "none"
    episodes: int = 400
    seed: int = 42
    learning_rate: float = 0.1
    discount_factor: float = 0.99
    epsilon: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995
    temperature: float = 1.0
    ucb_c: float = 1.4
    is_slippery: bool = True
    hidden_dim: int = 128
    batch_size: int = 64
    warmup_steps: int = 300
    train_freq: int = 2
    target_update_freq: int = 10
    max_steps: int = 300
    run_name: str = ""


def sanitize_run_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", (name or "").strip()).strip("_.")
    return cleaned or f"run_{int(time.time())}"


def _build_agent(
    cfg: ExperimentConfig,
    obs_space: gym.spaces.Space,
    action_space: gym.spaces.Space,
) -> tuple[Any, Optional[StateDiscretizer], bool]:
    algo = cfg.algorithm.lower()
    is_neural = algo in {"dqn", "double_dqn"}
    discretizer: Optional[StateDiscretizer] = None

    if algo == "random":
        return RandomAgent(action_space, seed=cfg.seed), None, False

    if is_neural:
        s_dim = state_dim_for_neural(obs_space)
        cls = DoubleDQNAgent if algo == "double_dqn" else DQNAgent
        lr = cfg.learning_rate if cfg.learning_rate <= 0.05 else 1e-3
        agent = cls(
            state_dim=s_dim,
            action_dim=int(action_space.n),
            learning_rate=lr,
            discount_factor=cfg.discount_factor,
            epsilon=cfg.epsilon,
            epsilon_min=cfg.epsilon_min,
            epsilon_decay=cfg.epsilon_decay,
            batch_size=cfg.batch_size,
            target_update_freq=cfg.target_update_freq,
            hidden_dim=cfg.hidden_dim,
            exploration=cfg.exploration,
            temperature=cfg.temperature,
            ucb_c=cfg.ucb_c,
            seed=cfg.seed,
        )
        return agent, None, True

    discretizer = StateDiscretizer(obs_space, bins=8)
    cls = SARSAAgent if algo == "sarsa" else QLearningAgent
    agent = cls(
        n_states=discretizer.n_states,
        n_actions=int(action_space.n),
        learning_rate=cfg.learning_rate,
        discount_factor=cfg.discount_factor,
        epsilon=cfg.epsilon,
        epsilon_min=cfg.epsilon_min,
        epsilon_decay=cfg.epsilon_decay,
        exploration=cfg.exploration,
        temperature=cfg.temperature,
        ucb_c=cfg.ucb_c,
        seed=cfg.seed,
    )
    return agent, discretizer, False


def _policy_snapshot(
    agent: Any,
    env: gym.Env,
    env_id: str,
    is_neural: bool,
    obs_space: gym.spaces.Space,
) -> Optional[Dict[str, Any]]:
    """Extract per-cell Q-values & best actions for grid environments like FrozenLake."""
    if not env_id.startswith("FrozenLake"):
        return None
    desc_raw = getattr(env.unwrapped, "desc", None)
    if desc_raw is None:
        return None
    grid = [[cell.decode("utf-8") if isinstance(cell, (bytes, bytearray)) else str(cell) for cell in row] for row in desc_raw]
    rows, cols = len(grid), len(grid[0])
    n_states = rows * cols
    actions: List[int] = []
    values: List[float] = []
    for s in range(n_states):
        if hasattr(agent, "get_q_values"):
            q = agent.get_q_values(s)
        elif hasattr(agent, "q_values") and is_neural:
            q = agent.q_values(encode_neural_obs(s, obs_space))
        else:
            q = np.zeros(int(env.action_space.n))
        actions.append(int(np.argmax(q)))
        values.append(float(np.max(q)))
    return {"rows": rows, "cols": cols, "grid": grid, "actions": actions, "values": values}


def run_experiment_stream(cfg: ExperimentConfig, results_root: Path) -> Iterator[Dict[str, Any]]:
    """Train an RL agent while yielding live episode/progress events for SSE streaming."""
    env_meta = SUPPORTED_ENVS.get(cfg.env_id, SUPPORTED_ENVS["FrozenLake-v1"])
    success_threshold = float(env_meta["success_threshold"])
    max_steps = int(cfg.max_steps or env_meta["max_steps"])

    set_seed(cfg.seed)
    env, obs_space, action_space = make_env(cfg.env_id, seed=cfg.seed, is_slippery=cfg.is_slippery)
    agent, discretizer, is_neural = _build_agent(cfg, obs_space, action_space)

    default_name = f"{cfg.env_id.lower()}_{cfg.algorithm}_{cfg.exploration}_{cfg.reward_shaping}"
    run_name = sanitize_run_name(cfg.run_name or default_name)
    run_dir = results_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    rewards: List[float] = []
    shaped_rewards: List[float] = []
    successes: List[bool] = []
    losses: List[float] = []
    epsilons: List[float] = []
    steps_list: List[int] = []

    global_step = 0
    emit_every = max(1, cfg.episodes // 40)
    csv_path = run_dir / "training_log.csv"

    yield {
        "type": "started",
        "run_name": run_name,
        "env_id": cfg.env_id,
        "algorithm": cfg.algorithm,
        "episodes": cfg.episodes,
    }

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["episode", "reward", "shaped_reward", "success", "epsilon", "steps", "avg_loss"],
        )
        writer.writeheader()

        for episode in range(1, cfg.episodes + 1):
            raw_obs, _ = env.reset(seed=cfg.seed + episode)
            state_vec = encode_neural_obs(raw_obs, obs_space) if is_neural else (discretizer.encode(raw_obs) if discretizer else raw_obs)
            done = False
            ep_reward = 0.0
            ep_shaped = 0.0
            ep_steps = 0
            ep_losses: List[float] = []

            if cfg.algorithm == "sarsa":
                action = agent.select_action(state_vec, training=True)

            while not done and ep_steps < max_steps:
                if cfg.algorithm != "sarsa":
                    action = agent.select_action(state_vec, training=True)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                done = bool(terminated or truncated)

                shaped = shape_reward(
                    cfg.env_id,
                    raw_obs,
                    next_obs,
                    float(reward),
                    bool(terminated),
                    cfg.reward_shaping,
                    cfg.discount_factor,
                    env,
                )

                next_vec = encode_neural_obs(next_obs, obs_space) if is_neural else (discretizer.encode(next_obs) if discretizer else next_obs)

                if is_neural:
                    agent.remember(state_vec, action, shaped, next_vec, done)
                    if global_step >= min(cfg.warmup_steps, cfg.batch_size * 4) and global_step % cfg.train_freq == 0:
                        loss = agent.train_step()
                        if loss is not None:
                            losses.append(loss)
                            ep_losses.append(loss)
                elif cfg.algorithm == "sarsa":
                    next_action = agent.select_action(next_vec, training=True) if not done else 0
                    loss_td = abs(agent.update(state_vec, action, shaped, next_vec, done, next_action=next_action))
                    ep_losses.append(loss_td)
                    action = next_action
                elif cfg.algorithm == "q_learning":
                    loss_td = abs(agent.update(state_vec, action, shaped, next_vec, done))
                    ep_losses.append(loss_td)

                raw_obs = next_obs
                state_vec = next_vec
                ep_reward += float(reward)
                ep_shaped += float(shaped)
                ep_steps += 1
                global_step += 1

            if hasattr(agent, "decay_epsilon"):
                agent.decay_epsilon()

            success = ep_reward >= success_threshold
            avg_loss = float(np.mean(ep_losses)) if ep_losses else 0.0
            cur_eps = float(getattr(agent, "epsilon", 0.0))

            rewards.append(ep_reward)
            shaped_rewards.append(ep_shaped)
            successes.append(success)
            epsilons.append(cur_eps)
            steps_list.append(ep_steps)

            writer.writerow(
                {
                    "episode": episode,
                    "reward": ep_reward,
                    "shaped_reward": ep_shaped,
                    "success": int(success),
                    "epsilon": cur_eps,
                    "steps": ep_steps,
                    "avg_loss": avg_loss,
                }
            )

            if episode % emit_every == 0 or episode == cfg.episodes:
                window = max(5, min(25, len(rewards)))
                yield {
                    "type": "progress",
                    "episode": episode,
                    "episodes": cfg.episodes,
                    "reward": ep_reward,
                    "moving_avg": moving_average(rewards[-window:], window)[-1],
                    "success_rate": success_rate(successes[-window:]),
                    "epsilon": cur_eps,
                    "avg_loss": avg_loss,
                }

    window = max(5, min(50, max(5, cfg.episodes // 8)))
    plot_rewards(rewards, window=window, title=f"{ALGORITHMS.get(cfg.algorithm, cfg.algorithm)} on {cfg.env_id}", save_path=run_dir / "rewards.png")
    plot_success_rate(successes, window=window, title=f"Success Rate on {cfg.env_id}", save_path=run_dir / "success_rate.png")
    if losses:
        plot_losses(losses, window=min(window, len(losses)), title=f"TD Loss on {cfg.env_id}", save_path=run_dir / "losses.png")

    ckpt_name = "agent.pt" if is_neural else "agent.pkl"
    if hasattr(agent, "save"):
        agent.save(run_dir / ckpt_name)

    summary = summarize_rewards(rewards)
    summary["success_rate"] = success_rate(successes)
    summary["episodes_to_solve"] = episodes_to_solve(rewards, success_threshold, window=min(25, len(rewards)))

    policy_map = _policy_snapshot(agent, env, cfg.env_id, is_neural, obs_space)
    meta = {
        "run_name": run_name,
        "config": asdict(cfg),
        "summary": summary,
        "checkpoint": ckpt_name if hasattr(agent, "save") else None,
        "policy_map": policy_map,
        "timestamp": int(time.time()),
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    env.close()

    yield {
        "type": "completed",
        "run_name": run_name,
        "summary": summary,
        "policy_map": policy_map,
    }


def list_runs(results_root: Path) -> List[Dict[str, Any]]:
    """Return metadata and summary stats for all saved runs in results_root."""
    if not results_root.exists():
        return []
    items: List[Dict[str, Any]] = []
    for path in sorted(results_root.iterdir()):
        if not path.is_dir() or not (path / "training_log.csv").is_file():
            continue
        meta_path = path / "run_meta.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                items.append(meta)
                continue
            except Exception:
                pass
        # Fallback for legacy CLI runs without run_meta.json
        rewards: List[float] = []
        successes: List[bool] = []
        with (path / "training_log.csv").open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                r = float(row.get("reward", 0.0))
                rewards.append(r)
                if "frozenlake" in path.name.lower():
                    successes.append(r >= 1.0)
                else:
                    successes.append(bool(int(float(row.get("success", 0)))))
        summary = summarize_rewards(rewards)
        summary["success_rate"] = success_rate(successes)
        summary["episodes_to_solve"] = episodes_to_solve(rewards, 1.0 if "frozenlake" in path.name.lower() else 195.0)
        items.append({
            "run_name": path.name,
            "config": {
                "env_id": "FrozenLake-v1" if "frozenlake" in path.name.lower() else "CartPole-v1",
                "algorithm": "dqn" if "dqn" in path.name.lower() else "q_learning",
                "exploration": "epsilon_greedy",
                "reward_shaping": "none",
                "episodes": len(rewards),
            },
            "summary": summary,
            "checkpoint": "agent.pt" if (path / "agent.pt").exists() else ("agent.pkl" if (path / "agent.pkl").exists() else None),
        })
    return items


def load_run_series(run_dir: Path, window: int = 25) -> Dict[str, Any]:
    """Load CSV curves + metadata for a single saved run."""
    csv_path = run_dir / "training_log.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Run '{run_dir.name}' not found")

    episodes: List[int] = []
    rewards: List[float] = []
    shaped_rewards: List[float] = []
    successes: List[bool] = []
    epsilons: List[float] = []
    steps: List[int] = []
    losses: List[float] = []

    is_lake = "frozenlake" in run_dir.name.lower()
    with csv_path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            ep = int(float(row["episode"]))
            r = float(row["reward"])
            episodes.append(ep)
            rewards.append(r)
            shaped_rewards.append(float(row.get("shaped_reward", r)))
            successes.append((r >= 1.0) if is_lake else bool(int(float(row.get("success", 0)))))
            epsilons.append(float(row.get("epsilon", 0.0)))
            steps.append(int(float(row.get("steps", 0))))
            losses.append(float(row.get("avg_loss", 0.0)))

    meta_path = run_dir / "run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    summary = summarize_rewards(rewards)
    summary["success_rate"] = success_rate(successes)
    if "config" not in meta:
        meta["config"] = {
            "env_id": "FrozenLake-v1" if is_lake else "CartPole-v1",
            "algorithm": "dqn" if "dqn" in run_dir.name.lower() else "q_learning",
            "exploration": "epsilon_greedy",
            "reward_shaping": "none",
            "episodes": len(rewards),
        }
    env_id = meta["config"].get("env_id", "FrozenLake-v1" if is_lake else "CartPole-v1")
    thresh = float(SUPPORTED_ENVS.get(env_id, {}).get("success_threshold", 0.0))
    summary["episodes_to_solve"] = episodes_to_solve(rewards, thresh, window=window)

    if env_id.startswith("FrozenLake") and not meta.get("policy_map"):
        try:
            env, obs_space, _ = make_env(env_id, seed=42, is_slippery=bool(meta["config"].get("is_slippery", True)))
            agent, _, is_neural = _load_saved_agent(run_dir, env, env_id, meta["config"])
            meta["policy_map"] = _policy_snapshot(agent, env, env_id, is_neural, obs_space)
            env.close()
        except Exception:
            pass

    return {
        "run_name": run_dir.name,
        "meta": meta,
        "summary": summary,
        "series": {
            "episodes": episodes,
            "rewards": rewards,
            "moving_avg": moving_average(rewards, min(window, max(1, len(rewards)))),
            "shaped_rewards": shaped_rewards,
            "success_curve": moving_average([1.0 if s else 0.0 for s in successes], min(window, max(1, len(successes)))),
            "epsilons": epsilons,
            "steps": steps,
            "losses": losses,
        },
        "assets": sorted([f.name for f in run_dir.iterdir() if f.is_file()]),
    }


def _load_saved_agent(run_dir: Path, env: gym.Env, env_id: str, cfg: Dict[str, Any]) -> tuple[Any, Optional[StateDiscretizer], bool]:
    algo = str(cfg.get("algorithm", "q_learning")).lower()
    if (run_dir / "agent.pt").is_file():
        agent = DQNAgent.load(run_dir / "agent.pt")
        return agent, None, True
    if (run_dir / "agent.pkl").is_file():
        cls = SARSAAgent if algo == "sarsa" else QLearningAgent
        agent = cls.load(run_dir / "agent.pkl")
        discretizer = StateDiscretizer(env.observation_space, bins=8) if not isinstance(env.observation_space, gym.spaces.Discrete) else None
        return agent, discretizer, False
    return RandomAgent(env.action_space), None, False


def simulate_rollout(
    run_dir: Path,
    seed: int = 101,
    regime: str = "nominal",
    max_steps: int = 300,
) -> Dict[str, Any]:
    """Run one deterministic evaluation episode and return frame-by-frame telemetry for UI canvas."""
    meta_path = run_dir / "run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    cfg = meta.get("config", {})
    env_id = cfg.get("env_id", "FrozenLake-v1" if "frozenlake" in run_dir.name.lower() else "CartPole-v1")
    is_slippery = bool(cfg.get("is_slippery", True))
    if env_id.startswith("FrozenLake") and regime == "deterministic":
        is_slippery = False
    elif env_id.startswith("FrozenLake") and regime == "slippery":
        is_slippery = True

    env, obs_space, _ = make_env(env_id, seed=seed, is_slippery=is_slippery)
    apply_generalization_perturbation(env, env_id, regime)
    agent, discretizer, is_neural = _load_saved_agent(run_dir, env, env_id, cfg)

    raw_obs, _ = env.reset(seed=seed)
    done = False
    step_idx = 0
    total_reward = 0.0
    frames: List[Dict[str, Any]] = []

    def obs_payload(o: Any) -> Any:
        if isinstance(o, (int, np.integer)):
            return int(o)
        return [round(float(v), 4) for v in np.asarray(o).reshape(-1)]

    frames.append({"step": 0, "obs": obs_payload(raw_obs), "action": None, "reward": 0.0, "total_reward": 0.0})

    while not done and step_idx < max_steps:
        state_vec = encode_neural_obs(raw_obs, obs_space) if is_neural else (discretizer.encode(raw_obs) if discretizer else raw_obs)
        action = int(agent.select_action(state_vec, training=False))
        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = bool(terminated or truncated)
        total_reward += float(reward)
        step_idx += 1
        frames.append({
            "step": step_idx,
            "obs": obs_payload(next_obs),
            "action": action,
            "reward": float(reward),
            "total_reward": round(total_reward, 4),
            "done": done,
        })
        raw_obs = next_obs

    grid = None
    if env_id.startswith("FrozenLake"):
        desc = getattr(env.unwrapped, "desc", None)
        if desc is not None:
            grid = [[c.decode("utf-8") if isinstance(c, (bytes, bytearray)) else str(c) for c in row] for row in desc]

    policy_map = _policy_snapshot(agent, env, env_id, is_neural, obs_space)
    env.close()

    thresh = float(SUPPORTED_ENVS.get(env_id, {}).get("success_threshold", 0.0))
    return {
        "run_name": run_dir.name,
        "env_id": env_id,
        "regime": regime,
        "total_reward": round(total_reward, 4),
        "steps": step_idx,
        "success": total_reward >= thresh,
        "grid": grid,
        "policy_map": policy_map,
        "frames": frames,
    }


def evaluate_generalization(run_dir: Path, episodes: int = 20, seed: int = 200) -> Dict[str, Any]:
    """Compare trained checkpoint performance across nominal vs shifted dynamics regimes."""
    meta_path = run_dir / "run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    cfg = meta.get("config", {})
    env_id = cfg.get("env_id", "FrozenLake-v1" if "frozenlake" in run_dir.name.lower() else "CartPole-v1")

    if env_id.startswith("FrozenLake"):
        regimes = ["deterministic", "slippery"]
    elif env_id.startswith("CartPole"):
        regimes = ["nominal", "heavy_gravity", "short_pole", "high_wind"]
    elif env_id.startswith("MountainCar"):
        regimes = ["nominal", "heavy_gravity", "low_power"]
    else:
        regimes = ["nominal"]

    thresh = float(SUPPORTED_ENVS.get(env_id, {}).get("success_threshold", 0.0))
    results: List[Dict[str, Any]] = []

    for regime in regimes:
        is_slip = False if regime == "deterministic" else (True if regime == "slippery" else bool(cfg.get("is_slippery", True)))
        env, obs_space, _ = make_env(env_id, seed=seed, is_slippery=is_slip)
        apply_generalization_perturbation(env, env_id, regime)
        agent, discretizer, is_neural = _load_saved_agent(run_dir, env, env_id, cfg)

        ep_rewards: List[float] = []
        ep_successes: List[bool] = []
        max_steps = int(SUPPORTED_ENVS.get(env_id, {}).get("max_steps", 300))

        for ep in range(episodes):
            raw_obs, _ = env.reset(seed=seed + ep)
            done = False
            steps = 0
            tot = 0.0
            while not done and steps < max_steps:
                state_vec = encode_neural_obs(raw_obs, obs_space) if is_neural else (discretizer.encode(raw_obs) if discretizer else raw_obs)
                action = int(agent.select_action(state_vec, training=False))
                raw_obs, r, term, trunc, _ = env.step(action)
                tot += float(r)
                steps += 1
                done = bool(term or trunc)
            ep_rewards.append(tot)
            ep_successes.append(tot >= thresh)
        env.close()

        summary = summarize_rewards(ep_rewards)
        summary["success_rate"] = success_rate(ep_successes)
        results.append({"regime": regime, "summary": summary})

    return {"run_name": run_dir.name, "env_id": env_id, "episodes": episodes, "regimes": results}
