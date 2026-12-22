"""Shared exploration strategies for tabular and deep RL agents."""

from __future__ import annotations

import numpy as np

EXPLORATION_STRATEGIES = ("epsilon_greedy", "boltzmann", "ucb")


def select_with_exploration(
    q_values: np.ndarray,
    strategy: str,
    rng: np.random.Generator,
    epsilon: float = 0.1,
    temperature: float = 1.0,
    ucb_c: float = 1.4,
    counts: np.ndarray | None = None,
    training: bool = True,
) -> int:
    """Choose an action from estimated Q-values under the configured exploration rule."""
    n_actions = int(q_values.shape[0])
    if not training:
        max_q = np.max(q_values)
        best = np.flatnonzero(np.isclose(q_values, max_q))
        return int(rng.choice(best)) if len(best) > 1 else int(best[0])

    mode = (strategy or "epsilon_greedy").lower()
    if mode == "boltzmann":
        tau = max(0.05, float(temperature))
        scaled = (q_values - np.max(q_values)) / tau
        exp_q = np.exp(np.clip(scaled, -30.0, 30.0))
        probs = exp_q / np.sum(exp_q)
        return int(rng.choice(n_actions, p=probs))

    if mode == "ucb":
        action_counts = counts if counts is not None else np.zeros(n_actions, dtype=np.float64)
        total = max(1.0, float(np.sum(action_counts)))
        bonus = float(ucb_c) * np.sqrt(np.log(total + 1.0) / (action_counts + 1.0))
        ucb_scores = q_values + bonus
        max_score = np.max(ucb_scores)
        best = np.flatnonzero(np.isclose(ucb_scores, max_score))
        return int(rng.choice(best)) if len(best) > 1 else int(best[0])

    # Default: epsilon-greedy
    if rng.random() < epsilon:
        return int(rng.integers(n_actions))
    max_q = np.max(q_values)
    best = np.flatnonzero(np.isclose(q_values, max_q))
    return int(rng.choice(best)) if len(best) > 1 else int(best[0])
