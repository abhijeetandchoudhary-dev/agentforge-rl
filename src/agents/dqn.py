"""Deep Q-Network (DQN) & Double DQN agents with experience replay and exploration strategies."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from src.agents.exploration import select_with_exploration
from src.utils.replay_buffer import ReplayBuffer


class QNetwork(nn.Module):
    """Two-hidden-layer MLP Q-function approximator."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class DQNAgent:
    """DQN / Double DQN with target network, replay buffer, and pluggable exploration."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        learning_rate: float = 1e-3,
        discount_factor: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
        batch_size: int = 64,
        buffer_capacity: int = 100_000,
        target_update_freq: int = 10,
        hidden_dim: int = 128,
        double_dqn: bool = False,
        exploration: str = "epsilon_greedy",
        temperature: float = 1.0,
        temperature_min: float = 0.1,
        ucb_c: float = 1.4,
        device: Optional[str] = None,
        seed: int = 42,
    ) -> None:
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.learning_rate = float(learning_rate)
        self.discount_factor = float(discount_factor)
        self.epsilon = float(epsilon)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.batch_size = int(batch_size)
        self.target_update_freq = int(target_update_freq)
        self.hidden_dim = int(hidden_dim)
        self.double_dqn = bool(double_dqn)
        self.exploration = exploration
        self.temperature = float(temperature)
        self.temperature_min = float(temperature_min)
        self.ucb_c = float(ucb_c)

        torch.manual_seed(seed)
        # Lightweight 128-MLP trains faster and avoids host-transfer overhead on CPU for low-dim Gym states
        self.device = torch.device(device or "cpu")

        self.q_network = QNetwork(self.state_dim, self.action_dim, self.hidden_dim).to(self.device)
        self.target_network = copy.deepcopy(self.q_network).to(self.device)
        self.target_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.learning_rate)
        self.replay_buffer = ReplayBuffer(buffer_capacity)
        self.rng = np.random.default_rng(seed)
        self.train_steps = 0
        self._ucb_buckets: Dict[tuple[int, ...], np.ndarray] = {}

    def reset(self) -> None:
        """No episode-local state for DQN."""

    def _to_tensor(self, state: Any) -> torch.Tensor:
        array = np.asarray(state, dtype=np.float32).reshape(1, -1)
        return torch.from_numpy(array).to(self.device)

    def _bucket_key(self, state: Any) -> tuple[int, ...]:
        arr = np.asarray(state, dtype=np.float32).reshape(-1)
        return tuple(int(round(float(x) * 2.0)) for x in arr[:4])

    def select_action(self, state: Any, training: bool = True) -> int:
        """Select action via epsilon-greedy, Boltzmann softmax, or quantized UCB bonus."""
        with torch.no_grad():
            q_values = self.q_network(self._to_tensor(state)).cpu().numpy().reshape(-1)

        counts = None
        if self.exploration == "ucb" and training:
            key = self._bucket_key(state)
            counts = self._ucb_buckets.setdefault(key, np.zeros(self.action_dim, dtype=np.float64))

        action = select_with_exploration(
            q_values=q_values,
            strategy=self.exploration,
            rng=self.rng,
            epsilon=self.epsilon,
            temperature=self.temperature,
            ucb_c=self.ucb_c,
            counts=counts,
            training=training,
        )
        if counts is not None and training:
            counts[action] += 1.0
        return action

    def remember(
        self,
        state: Any,
        action: int,
        reward: float,
        next_state: Any,
        done: bool,
    ) -> None:
        """Store transition in replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)

    def train_step(self) -> Optional[float]:
        """Sample a mini-batch and perform one gradient descent step (DQN or Double DQN)."""
        if len(self.replay_buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)

        states_t = torch.from_numpy(states).to(self.device)
        actions_t = torch.from_numpy(actions).long().to(self.device)
        rewards_t = torch.from_numpy(rewards).to(self.device)
        next_states_t = torch.from_numpy(next_states).to(self.device)
        dones_t = torch.from_numpy(dones).to(self.device)

        q_values = self.q_network(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            if self.double_dqn:
                best_actions = self.q_network(next_states_t).argmax(dim=1, keepdim=True)
                next_q = self.target_network(next_states_t).gather(1, best_actions).squeeze(1)
            else:
                next_q = self.target_network(next_states_t).max(dim=1).values
            targets = rewards_t + self.discount_factor * next_q * (1.0 - dones_t)

        loss = nn.functional.smooth_l1_loss(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_network.parameters(), 10.0)
        self.optimizer.step()

        self.train_steps += 1
        if self.train_steps % self.target_update_freq == 0:
            self.update_target_network()

        return float(loss.item())

    def update_target_network(self) -> None:
        """Hard-copy online weights into the target network."""
        self.target_network.load_state_dict(self.q_network.state_dict())

    def decay_epsilon(self) -> None:
        """Decay exploration parameters after each episode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.temperature = max(self.temperature_min, self.temperature * self.epsilon_decay)

    def save(self, path: Union[str, Path]) -> None:
        """Save online network weights and training metadata."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "q_network": self.q_network.state_dict(),
                "target_network": self.target_network.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "train_steps": self.train_steps,
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
                "learning_rate": self.learning_rate,
                "discount_factor": self.discount_factor,
                "epsilon_min": self.epsilon_min,
                "epsilon_decay": self.epsilon_decay,
                "batch_size": self.batch_size,
                "target_update_freq": self.target_update_freq,
                "hidden_dim": self.hidden_dim,
                "double_dqn": self.double_dqn,
                "exploration": self.exploration,
                "temperature": self.temperature,
                "temperature_min": self.temperature_min,
                "ucb_c": self.ucb_c,
            },
            path,
        )

    @classmethod
    def load(cls, path: Union[str, Path], device: Optional[str] = None) -> "DQNAgent":
        """Load agent checkpoint from disk."""
        checkpoint = torch.load(path, map_location=device or "cpu", weights_only=False)
        agent = cls(
            state_dim=checkpoint["state_dim"],
            action_dim=checkpoint["action_dim"],
            learning_rate=checkpoint["learning_rate"],
            discount_factor=checkpoint["discount_factor"],
            epsilon=checkpoint["epsilon"],
            epsilon_min=checkpoint["epsilon_min"],
            epsilon_decay=checkpoint["epsilon_decay"],
            batch_size=checkpoint["batch_size"],
            target_update_freq=checkpoint["target_update_freq"],
            hidden_dim=checkpoint.get("hidden_dim", 128),
            double_dqn=checkpoint.get("double_dqn", False),
            exploration=checkpoint.get("exploration", "epsilon_greedy"),
            temperature=checkpoint.get("temperature", 1.0),
            temperature_min=checkpoint.get("temperature_min", 0.1),
            ucb_c=checkpoint.get("ucb_c", 1.4),
            device=device,
        )
        agent.q_network.load_state_dict(checkpoint["q_network"])
        agent.target_network.load_state_dict(checkpoint["target_network"])
        agent.optimizer.load_state_dict(checkpoint["optimizer"])
        agent.train_steps = checkpoint.get("train_steps", 0)
        return agent

    def q_values(self, state: Any) -> np.ndarray:
        """Return Q-values for all actions."""
        with torch.no_grad():
            values = self.q_network(self._to_tensor(state)).cpu().numpy().reshape(-1)
        return values


class DoubleDQNAgent(DQNAgent):
    """Double DQN convenience subclass with decoupled action selection and target evaluation."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["double_dqn"] = True
        super().__init__(*args, **kwargs)
