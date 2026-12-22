"""Environment factory, observation encoding, reward shaping, and generalization helpers."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np

from src.utils.seeding import set_seed

SUPPORTED_ENVS: Dict[str, Dict[str, Any]] = {
    "FrozenLake-v1": {
        "label": "FrozenLake 4x4",
        "paradigm": "discrete",
        "default_episodes": 600,
        "success_threshold": 1.0,
        "max_steps": 100,
    },
    "FrozenLake8x8-v1": {
        "label": "FrozenLake 8x8",
        "paradigm": "discrete",
        "default_episodes": 1200,
        "success_threshold": 1.0,
        "max_steps": 200,
    },
    "CartPole-v1": {
        "label": "CartPole-v1",
        "paradigm": "continuous",
        "default_episodes": 200,
        "success_threshold": 195.0,
        "max_steps": 500,
    },
    "MountainCar-v0": {
        "label": "MountainCar-v0",
        "paradigm": "continuous",
        "default_episodes": 250,
        "success_threshold": -110.0,
        "max_steps": 200,
    },
    "Acrobot-v1": {
        "label": "Acrobot-v1",
        "paradigm": "continuous",
        "default_episodes": 200,
        "success_threshold": -100.0,
        "max_steps": 500,
    },
}

SHAPING_MODES = ("none", "potential", "dense")


def make_env(
    env_id: str,
    seed: int = 42,
    render_mode: Optional[str] = None,
    is_slippery: bool = True,
    **kwargs: Any,
) -> Tuple[gym.Env, gym.spaces.Space, gym.spaces.Space]:
    """Create a Gymnasium environment with synchronized random seeds."""
    make_kwargs = dict(kwargs)
    if render_mode is not None:
        make_kwargs["render_mode"] = render_mode

    actual_id = env_id
    if env_id == "FrozenLake8x8-v1":
        actual_id = "FrozenLake-v1"
        make_kwargs.setdefault("map_name", "8x8")

    if actual_id.startswith("FrozenLake"):
        make_kwargs.setdefault("is_slippery", is_slippery)

    env = gym.make(actual_id, **make_kwargs)
    set_seed(seed, env=env)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)

    return env, env.observation_space, env.action_space


def state_dim_for_neural(obs_space: gym.spaces.Space) -> int:
    """Return input vector size needed by MLP Q-networks for discrete or Box spaces."""
    if isinstance(obs_space, gym.spaces.Discrete):
        return int(obs_space.n)
    return int(np.prod(obs_space.shape))


def encode_neural_obs(obs: Any, obs_space: gym.spaces.Space) -> np.ndarray:
    """Convert Discrete or continuous Box observation into a 1-D float32 feature vector."""
    if isinstance(obs_space, gym.spaces.Discrete):
        vec = np.zeros(int(obs_space.n), dtype=np.float32)
        vec[int(obs)] = 1.0
        return vec
    return np.asarray(obs, dtype=np.float32).reshape(-1)


class StateDiscretizer:
    """Bins low-dimensional continuous spaces so tabular Q-learning / SARSA can run on them."""

    def __init__(self, obs_space: gym.spaces.Space, bins: int = 8) -> None:
        self.obs_space = obs_space
        self.is_discrete = isinstance(obs_space, gym.spaces.Discrete)
        if self.is_discrete:
            self.n_states = int(obs_space.n)
            self.bins = 1
            self.low = np.zeros(1)
            self.high = np.ones(1)
            return

        low = np.asarray(obs_space.low, dtype=np.float64).copy()
        high = np.asarray(obs_space.high, dtype=np.float64).copy()
        # Clamp infinite velocities (e.g., CartPole) to practical physical bounds
        low = np.where(np.isfinite(low), np.clip(low, -5.0, 5.0), -3.2)
        high = np.where(np.isfinite(high), np.clip(high, -5.0, 5.0), 3.2)
        # Keep tabular space tractable (8 bins capped across <= 4 dims)
        dims = min(len(low), 4)
        self.dims = dims
        self.bins = bins if dims <= 2 else min(bins, 6)
        self.low = low[:dims]
        self.high = high[:dims]
        self.n_states = int(self.bins ** dims)

    def encode(self, obs: Any) -> int:
        if self.is_discrete:
            return int(obs)
        arr = np.asarray(obs, dtype=np.float64).reshape(-1)[: self.dims]
        norm = (arr - self.low) / np.maximum(1e-6, self.high - self.low)
        idx_per_dim = np.clip((norm * self.bins).astype(int), 0, self.bins - 1)
        flat = 0
        for val in idx_per_dim:
            flat = flat * self.bins + int(val)
        return int(flat)


def _potential(env_id: str, obs: Any, env: gym.Env) -> float:
    """Domain-specific potential function Phi(s) for policy-invariant shaping."""
    if env_id.startswith("FrozenLake"):
        desc = getattr(env.unwrapped, "desc", None)
        side = int(desc.shape[0]) if desc is not None else 4
        s = int(obs)
        r, c = divmod(s, side)
        dist = abs((side - 1) - r) + abs((side - 1) - c)
        return 1.0 - (dist / max(1, 2 * (side - 1)))

    arr = np.asarray(obs, dtype=np.float64).reshape(-1)
    if env_id.startswith("CartPole") and len(arr) >= 3:
        x_pen = abs(arr[0]) / 2.4
        theta_pen = abs(arr[2]) / 0.2095
        return 1.0 - 0.35 * x_pen - 0.65 * theta_pen

    if env_id.startswith("MountainCar") and len(arr) >= 2:
        # Height + kinetic speed toward goal x=0.5
        pos, vel = float(arr[0]), float(arr[1])
        return (pos + 1.2) / 1.7 + 12.0 * abs(vel)

    if env_id.startswith("Acrobot") and len(arr) >= 4:
        # End-effector tip height above threshold
        return float(-arr[0] - (arr[0] * arr[2] - arr[1] * arr[3])) * 0.25

    return 0.0


def shape_reward(
    env_id: str,
    state: Any,
    next_state: Any,
    raw_reward: float,
    terminated: bool,
    shaping_mode: str,
    gamma: float,
    env: gym.Env,
) -> float:
    """Apply 'none', policy-invariant 'potential', or 'dense' heuristic reward shaping."""
    mode = (shaping_mode or "none").lower()
    if mode == "none":
        return float(raw_reward)

    if mode == "potential":
        phi_s = _potential(env_id, state, env)
        phi_ns = 0.0 if terminated else _potential(env_id, next_state, env)
        return float(raw_reward + (gamma * phi_ns - phi_s))

    # 'dense' heuristic shaping
    if env_id.startswith("FrozenLake"):
        if terminated and raw_reward <= 0.0:
            return -0.5
        if raw_reward > 0.0:
            return 2.0
        phi_s = _potential(env_id, state, env)
        phi_ns = _potential(env_id, next_state, env)
        return -0.015 + 0.25 * (phi_ns - phi_s)

    if env_id.startswith("CartPole"):
        if terminated:
            return -1.0
        arr = np.asarray(next_state, dtype=np.float64).reshape(-1)
        upright_bonus = max(0.0, 1.0 - abs(arr[2]) / 0.2095 - 0.25 * abs(arr[0]) / 2.4)
        return float(raw_reward + 0.35 * upright_bonus)

    if env_id.startswith("MountainCar"):
        arr = np.asarray(next_state, dtype=np.float64).reshape(-1)
        progress = max(0.0, float(arr[0]) + 0.5)
        return float(raw_reward + 0.4 * progress + 6.0 * abs(float(arr[1])))

    return float(raw_reward)


def apply_generalization_perturbation(env: gym.Env, env_id: str, regime: str) -> None:
    """Apply environment dynamics perturbations to evaluate out-of-distribution generalization."""
    if regime == "nominal":
        return
    unwrapped = env.unwrapped
    if env_id.startswith("CartPole"):
        if regime == "heavy_gravity":
            unwrapped.gravity = 14.0
        elif regime == "short_pole":
            unwrapped.length = 0.28
        elif regime == "high_wind":
            unwrapped.force_mag = 6.5
    elif env_id.startswith("MountainCar"):
        if regime == "heavy_gravity":
            unwrapped.gravity = 0.0033
        elif regime == "low_power":
            unwrapped.force = 0.00075
