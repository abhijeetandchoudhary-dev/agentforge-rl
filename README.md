# AgentForge RL Studio

An interactive Reinforcement Learning & M.Tech research playground built on **FastAPI**, **PyTorch**, **Gymnasium**, and a **Swiss Blueprint Vellum** workbench UI generated with Google Stitch (`http://127.0.0.1:8004/`).

## Features

- **Five RL Algorithms**: `QLearningAgent` (off-policy), `SARSAAgent` (on-policy), `DQNAgent` (experience replay + target net + Huber loss), `DoubleDQNAgent` (decoupled selection/evaluation), and `RandomAgent` baseline.
- **Exploration Strategies**: `epsilon_greedy`, `boltzmann` (Softmax with decaying temperature), and `ucb` (Upper Confidence Bound).
- **Reward Shaping Modes**: `none` (raw Gymnasium reward), `potential` (policy-invariant Potential-Based Reward Shaping $F(s,s') = \gamma \Phi(s') - \Phi(s)$), and `dense` heuristic shaping.
- **Five Environments**: `FrozenLake-v1` (4x4), `FrozenLake8x8-v1`, `CartPole-v1`, `MountainCar-v0`, and `Acrobot-v1` with observation encoding for both discrete/tabular and continuous/neural agents.
- **Live Streaming & Canvas Playback**: Real-time SSE reward/success curves, FrozenLake Q-value & greedy policy arrow heatmaps, interactive step-by-step HTML5 Canvas simulator, and 1-click multi-config M.Tech benchmark sweeps + out-of-distribution generalization evaluation (`heavy_gravity`, `short_pole`, `high_wind`, `slippery`).

## Quick Start (Windows)

```bat
setup.bat
run.bat
```

Or run manually from `.venv`:

```powershell
.\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8004
```

## Testing

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
