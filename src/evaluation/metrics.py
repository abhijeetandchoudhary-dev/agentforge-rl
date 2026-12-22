"""Evaluation and sample-efficiency metrics for RL agents."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence


def moving_average(values: Sequence[float], window: int) -> List[float]:
    """Compute a trailing moving average without dropping early indices."""
    if window <= 0:
        raise ValueError("window must be positive")
    if not values:
        return []

    result: List[float] = []
    running = 0.0
    for idx, val in enumerate(values):
        running += float(val)
        if idx >= window:
            running -= float(values[idx - window])
        denom = min(idx + 1, window)
        result.append(running / denom)
    return result


def summarize_rewards(rewards: Sequence[float]) -> Dict[str, float]:
    """Return descriptive statistics plus sample-efficiency metrics."""
    if not rewards:
        return {
            "count": 0,
            "mean": 0.0,
            "min": 0.0,
            "max": 0.0,
            "std": 0.0,
            "auc": 0.0,
            "final_window_mean": 0.0,
        }

    count = len(rewards)
    mean = sum(rewards) / count
    variance = sum((r - mean) ** 2 for r in rewards) / count
    tail_n = max(1, min(50, count // 5 or count))
    final_mean = sum(rewards[-tail_n:]) / tail_n
    return {
        "count": float(count),
        "mean": float(mean),
        "min": float(min(rewards)),
        "max": float(max(rewards)),
        "std": float(variance**0.5),
        "auc": float(sum(rewards)),
        "final_window_mean": float(final_mean),
    }


def success_rate(successes: Iterable[bool]) -> float:
    """Fraction of episodes marked successful."""
    success_list = list(successes)
    if not success_list:
        return 0.0
    return sum(1 for s in success_list if s) / len(success_list)


def episodes_to_solve(
    rewards: Sequence[float],
    threshold: float,
    window: int = 25,
) -> Optional[int]:
    """Return the first 1-indexed episode whose trailing moving average meets threshold."""
    if not rewards:
        return None
    ma = moving_average(rewards, min(window, len(rewards)))
    for idx, val in enumerate(ma, start=1):
        if val >= threshold:
            return idx
    return None
