"""End-to-end tests for M.Tech RL agents, reward shaping, exploration, and FastAPI studio."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from server import create_app
from src.agents.dqn import DoubleDQNAgent
from src.agents.sarsa import SARSAAgent
from src.envs.make_env import make_env, shape_reward


def test_sarsa_and_exploration_strategies(tmp_path: Path) -> None:
    for mode in ("epsilon_greedy", "boltzmann", "ucb"):
        agent = SARSAAgent(n_states=16, n_actions=4, exploration=mode, seed=7)
        a0 = agent.select_action(0, training=True)
        err = agent.update(0, a0, 1.0, 1, False, next_action=1)
        assert isinstance(err, float)
    ckpt = tmp_path / "sarsa.pkl"
    agent.save(ckpt)
    loaded = SARSAAgent.load(ckpt)
    assert loaded.exploration == "ucb"


def test_double_dqn_step_and_save(tmp_path: Path) -> None:
    import numpy as np

    agent = DoubleDQNAgent(state_dim=4, action_dim=2, batch_size=4, exploration="boltzmann", seed=1)
    assert agent.double_dqn is True
    for _ in range(8):
        s = np.random.rand(4).astype(np.float32)
        ns = np.random.rand(4).astype(np.float32)
        agent.remember(s, 0, 1.0, ns, False)
    loss = agent.train_step()
    assert loss is not None
    ckpt = tmp_path / "ddqn.pt"
    agent.save(ckpt)
    loaded = DoubleDQNAgent.load(ckpt)
    assert loaded.double_dqn is True


def test_reward_shaping_potential_and_dense() -> None:
    env, _, _ = make_env("FrozenLake-v1", seed=42, is_slippery=False)
    pbrs = shape_reward("FrozenLake-v1", 0, 1, 0.0, False, "potential", 0.99, env)
    dense = shape_reward("FrozenLake-v1", 0, 5, 0.0, True, "dense", 0.99, env)
    assert isinstance(pbrs, float) and pbrs != 0.0
    assert dense == -0.5
    env.close()


def test_studio_api_train_rollout_generalize_and_delete() -> None:
    client = TestClient(create_app())

    r_cfg = client.get("/api/config")
    assert r_cfg.status_code == 200
    assert "double_dqn" in r_cfg.json()["algorithms"]

    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "AgentForge RL" in r_idx.text
    assert "00 // ABOUT &amp; OPERATING GUIDE" in r_idx.text

    run_name = "pytest_tmp_sarsa_lake"
    try:
        r_train = client.post(
            "/api/train/stream",
            json={
                "env_id": "FrozenLake-v1",
                "algorithm": "sarsa",
                "exploration": "ucb",
                "reward_shaping": "potential",
                "episodes": 12,
                "seed": 3,
                "is_slippery": False,
                "run_name": run_name,
            },
        )
        assert r_train.status_code == 200
        events = [json.loads(line[6:]) for line in r_train.text.splitlines() if line.startswith("data: ")]
        assert any(e.get("type") == "completed" for e in events)

        r_rollout = client.get(f"/api/runs/{run_name}/rollout?regime=deterministic")
        assert r_rollout.status_code == 200
        assert len(r_rollout.json()["frames"]) >= 2

        r_gen = client.post(f"/api/runs/{run_name}/generalize?episodes=5")
        assert r_gen.status_code == 200
        assert len(r_gen.json()["regimes"]) == 2
    finally:
        client.delete(f"/api/runs/{run_name}")


def test_legacy_run_reconstructs_policy_map() -> None:
    client = TestClient(create_app())
    r = client.get("/api/runs/frozenlake_qlearning")
    if r.status_code == 200:
        data = r.json()
        pmap = data["meta"].get("policy_map")
        assert pmap is not None
        assert pmap["rows"] == 4 and pmap["cols"] == 4


def test_cartpole_double_dqn_mountaincar_and_compare_sweep() -> None:
    client = TestClient(create_app())
    cleanup = []
    try:
        # 1. Double DQN on CartPole-v1 + generalization shift
        cp_name = "pytest_tmp_cp_ddqn"
        cleanup.append(cp_name)
        r_cp = client.post(
            "/api/train/stream",
            json={
                "env_id": "CartPole-v1",
                "algorithm": "double_dqn",
                "exploration": "epsilon_greedy",
                "reward_shaping": "potential",
                "episodes": 5,
                "seed": 11,
                "max_steps": 40,
                "warmup_steps": 16,
                "batch_size": 8,
                "run_name": cp_name,
            },
        )
        assert r_cp.status_code == 200
        assert any('"type": "completed"' in ln for ln in r_cp.text.splitlines())

        r_cp_gen = client.post(f"/api/runs/{cp_name}/generalize?episodes=5")
        assert r_cp_gen.status_code == 200
        regimes = [x["regime"] for x in r_cp_gen.json()["regimes"]]
        assert set(regimes) == {"nominal", "heavy_gravity", "short_pole", "high_wind"}

        # 2. Tabular discretized Q-learning on MountainCar-v0
        mc_name = "pytest_tmp_mc_q"
        cleanup.append(mc_name)
        r_mc = client.post(
            "/api/train/stream",
            json={
                "env_id": "MountainCar-v0",
                "algorithm": "q_learning",
                "exploration": "boltzmann",
                "reward_shaping": "dense",
                "episodes": 5,
                "seed": 5,
                "max_steps": 30,
                "run_name": mc_name,
            },
        )
        assert r_mc.status_code == 200
        r_mc_roll = client.get(f"/api/runs/{mc_name}/rollout?regime=low_power&max_steps=30")
        assert r_mc_roll.status_code == 200
        assert len(r_mc_roll.json()["frames"]) >= 2

        # 3. Compare sweep stream across exploration strategies
        r_sw = client.post(
            "/api/compare/stream",
            json={
                "env_id": "FrozenLake-v1",
                "episodes": 10,
                "seed": 42,
                "is_slippery": False,
                "specs": [
                    {"label": "py_eps", "algorithm": "q_learning", "exploration": "epsilon_greedy", "reward_shaping": "none"},
                    {"label": "py_ucb", "algorithm": "q_learning", "exploration": "ucb", "reward_shaping": "potential"},
                ],
            },
        )
        assert r_sw.status_code == 200
        sw_events = [json.loads(line[6:]) for line in r_sw.text.splitlines() if line.startswith("data: ")]
        done_ev = [e for e in sw_events if e.get("type") == "sweep_completed"]
        assert len(done_ev) == 1
        cleanup.extend(done_ev[0]["run_names"])
        assert len(done_ev[0]["run_names"]) == 2
    finally:
        for name in cleanup:
            client.delete(f"/api/runs/{name}")
