"""Tabular Q-learning agent supporting epsilon-greedy, Boltzmann, and UCB exploration."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Union

import numpy as np

from src.agents.exploration import select_with_exploration


class QLearningAgent:
    """Off-policy temporal-difference control with pluggable exploration strategies."""

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        learning_rate: float = 0.1,
        discount_factor: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        exploration: str = "epsilon_greedy",
        temperature: float = 1.0,
        temperature_min: float = 0.12,
        ucb_c: float = 1.4,
        seed: int = 42,
    ) -> None:
        self.n_states = int(n_states)
        self.n_actions = int(n_actions)
        self.learning_rate = float(learning_rate)
        self.discount_factor = float(discount_factor)
        self.epsilon = float(epsilon)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.exploration = exploration
        self.temperature = float(temperature)
        self.temperature_min = float(temperature_min)
        self.ucb_c = float(ucb_c)
        self.rng = np.random.default_rng(seed)
        self.q_table = np.zeros((self.n_states, self.n_actions), dtype=np.float64)
        self.visit_counts = np.zeros((self.n_states, self.n_actions), dtype=np.float64)

    def reset(self) -> None:
        """Reset is a no-op; exploration schedule persists across episodes."""

    def _state_index(self, state: Any) -> int:
        if isinstance(state, (int, np.integer)):
            return int(state)
        return int(np.asarray(state).item())

    def select_action(self, state: Any, training: bool = True) -> int:
        """Select action via epsilon-greedy, Boltzmann softmax, or UCB."""
        state_idx = self._state_index(state)
        return select_with_exploration(
            q_values=self.q_table[state_idx],
            strategy=self.exploration,
            rng=self.rng,
            epsilon=self.epsilon,
            temperature=self.temperature,
            ucb_c=self.ucb_c,
            counts=self.visit_counts[state_idx],
            training=training,
        )

    def update(
        self,
        state: Any,
        action: int,
        reward: float,
        next_state: Any,
        done: bool,
    ) -> float:
        """Perform one off-policy Bellman Q-learning backup and return TD error."""
        s = self._state_index(state)
        ns = self._state_index(next_state)
        action = int(action)
        self.visit_counts[s, action] += 1.0

        target = float(reward)
        if not done:
            target += self.discount_factor * float(np.max(self.q_table[ns]))

        td_error = target - self.q_table[s, action]
        self.q_table[s, action] += self.learning_rate * td_error
        return float(td_error)

    def decay_epsilon(self) -> None:
        """Decay epsilon and Boltzmann temperature after each episode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.temperature = max(self.temperature_min, self.temperature * self.epsilon_decay)

    def save(self, path: Union[str, Path]) -> None:
        """Persist Q-table and hyperparameters to disk."""
        payload = {
            "agent_type": "q_learning",
            "q_table": self.q_table,
            "visit_counts": self.visit_counts,
            "n_states": self.n_states,
            "n_actions": self.n_actions,
            "learning_rate": self.learning_rate,
            "discount_factor": self.discount_factor,
            "epsilon": self.epsilon,
            "epsilon_min": self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,
            "exploration": self.exploration,
            "temperature": self.temperature,
            "temperature_min": self.temperature_min,
            "ucb_c": self.ucb_c,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump(payload, handle)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "QLearningAgent":
        """Load agent from a pickle checkpoint."""
        with Path(path).open("rb") as handle:
            payload = pickle.load(handle)
        agent = cls(
            n_states=payload["n_states"],
            n_actions=payload["n_actions"],
            learning_rate=payload["learning_rate"],
            discount_factor=payload["discount_factor"],
            epsilon=payload["epsilon"],
            epsilon_min=payload["epsilon_min"],
            epsilon_decay=payload["epsilon_decay"],
            exploration=payload.get("exploration", "epsilon_greedy"),
            temperature=payload.get("temperature", 1.0),
            temperature_min=payload.get("temperature_min", 0.12),
            ucb_c=payload.get("ucb_c", 1.4),
        )
        agent.q_table = payload["q_table"]
        if "visit_counts" in payload:
            agent.visit_counts = payload["visit_counts"]
        return agent

    def get_q_values(self, state: Any) -> np.ndarray:
        """Return Q-values for all actions in a state."""
        return self.q_table[self._state_index(state)].copy()

    def policy(self, state: Any) -> int:
        """Greedy action without exploration."""
        return self.select_action(state, training=False)
