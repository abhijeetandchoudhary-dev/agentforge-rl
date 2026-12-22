"""FastAPI backend for AgentForge RL Studio (Learning Agents Playground)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, Iterator, List

import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.agents.exploration import EXPLORATION_STRATEGIES
from src.envs.make_env import SHAPING_MODES, SUPPORTED_ENVS
from src.training.experiment import (
    ALGORITHMS,
    ExperimentConfig,
    evaluate_generalization,
    list_runs,
    load_run_series,
    run_experiment_stream,
    sanitize_run_name,
    simulate_rollout,
)

PROJECT_DIR = Path(__file__).resolve().parent
STATIC_DIR = PROJECT_DIR / "static"
RESULTS_DIR = PROJECT_DIR / "results"


class TrainRequest(BaseModel):
    env_id: str = "FrozenLake-v1"
    algorithm: str = "q_learning"
    exploration: str = "epsilon_greedy"
    reward_shaping: str = "none"
    episodes: int = Field(default=300, ge=5, le=10000)
    seed: int = 42
    learning_rate: float = Field(default=0.1, gt=0.0, le=1.0)
    discount_factor: float = Field(default=0.99, ge=0.0, le=1.0)
    epsilon: float = Field(default=1.0, ge=0.0, le=1.0)
    epsilon_min: float = Field(default=0.05, ge=0.0, le=1.0)
    epsilon_decay: float = Field(default=0.995, ge=0.8, le=1.0)
    temperature: float = Field(default=1.0, gt=0.0, le=10.0)
    ucb_c: float = Field(default=1.4, ge=0.0, le=10.0)
    is_slippery: bool = True
    hidden_dim: int = Field(default=128, ge=16, le=512)
    batch_size: int = Field(default=64, ge=8, le=256)
    warmup_steps: int = Field(default=200, ge=0, le=5000)
    train_freq: int = Field(default=2, ge=1, le=20)
    target_update_freq: int = Field(default=10, ge=1, le=200)
    max_steps: int = Field(default=250, ge=20, le=1000)
    run_name: str = ""


class SweepSpec(BaseModel):
    label: str
    algorithm: str
    exploration: str = "epsilon_greedy"
    reward_shaping: str = "none"


class CompareSweepRequest(BaseModel):
    env_id: str = "FrozenLake-v1"
    episodes: int = Field(default=250, ge=10, le=3000)
    seed: int = 42
    is_slippery: bool = False
    specs: List[SweepSpec]


def _resolve_run_dir(run_name: str) -> Path:
    safe = Path(run_name).name
    run_dir = RESULTS_DIR / safe
    if not safe or not run_dir.is_dir() or not (run_dir / "training_log.csv").is_file():
        raise HTTPException(status_code=404, detail=f"Run '{run_name}' not found")
    return run_dir


def create_app() -> FastAPI:
    app = FastAPI(title="AgentForge RL Studio", version="2.0.0")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        idx = STATIC_DIR / "index.html"
        if not idx.is_file():
            raise HTTPException(status_code=404, detail="Frontend assets not found")
        return FileResponse(str(idx))

    @app.get("/api/config")
    def get_config() -> Dict[str, Any]:
        return {
            "environments": SUPPORTED_ENVS,
            "algorithms": ALGORITHMS,
            "explorations": list(EXPLORATION_STRATEGIES),
            "shaping_modes": list(SHAPING_MODES),
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device": "cuda" if torch.cuda.is_available() else "cpu",
        }

    @app.get("/api/runs")
    def get_runs() -> Dict[str, Any]:
        return {"runs": list_runs(RESULTS_DIR)}

    @app.get("/api/runs/{run_name}")
    def get_run(run_name: str, window: int = Query(default=25, ge=2, le=200)) -> Dict[str, Any]:
        run_dir = _resolve_run_dir(run_name)
        return load_run_series(run_dir, window=window)

    @app.delete("/api/runs/{run_name}")
    def delete_run(run_name: str) -> Dict[str, Any]:
        run_dir = _resolve_run_dir(run_name)
        shutil.rmtree(run_dir)
        return {"status": "deleted", "runs": list_runs(RESULTS_DIR)}

    @app.get("/api/runs/{run_name}/asset/{filename}")
    def get_run_asset(run_name: str, filename: str) -> FileResponse:
        run_dir = _resolve_run_dir(run_name)
        safe_file = Path(filename).name
        fp = run_dir / safe_file
        if not fp.is_file():
            raise HTTPException(status_code=404, detail="Asset not found")
        return FileResponse(str(fp))

    @app.get("/api/runs/{run_name}/rollout")
    def rollout_run(
        run_name: str,
        seed: int = Query(default=101, ge=0, le=100000),
        regime: str = Query(default="nominal"),
        max_steps: int = Query(default=300, ge=20, le=600),
    ) -> Dict[str, Any]:
        run_dir = _resolve_run_dir(run_name)
        return simulate_rollout(run_dir, seed=seed, regime=regime, max_steps=max_steps)

    @app.post("/api/runs/{run_name}/generalize")
    def generalize_run(
        run_name: str,
        episodes: int = Query(default=20, ge=5, le=100),
        seed: int = Query(default=200, ge=0, le=100000),
    ) -> Dict[str, Any]:
        run_dir = _resolve_run_dir(run_name)
        return evaluate_generalization(run_dir, episodes=episodes, seed=seed)

    @app.post("/api/train/stream")
    def train_stream(req: TrainRequest) -> StreamingResponse:
        if req.env_id not in SUPPORTED_ENVS:
            raise HTTPException(status_code=400, detail=f"Unsupported env_id: {req.env_id}")
        if req.algorithm not in ALGORITHMS:
            raise HTTPException(status_code=400, detail=f"Unsupported algorithm: {req.algorithm}")

        cfg = ExperimentConfig(**req.model_dump())

        def events() -> Iterator[str]:
            try:
                for ev in run_experiment_stream(cfg, RESULTS_DIR):
                    yield f"data: {json.dumps(ev)}\n\n"
            except Exception as exc:
                yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.post("/api/compare/stream")
    def compare_stream(req: CompareSweepRequest) -> StreamingResponse:
        if req.env_id not in SUPPORTED_ENVS:
            raise HTTPException(status_code=400, detail=f"Unsupported env_id: {req.env_id}")
        if not req.specs:
            raise HTTPException(status_code=400, detail="Provide at least one experiment spec")

        def events() -> Iterator[str]:
            total = len(req.specs)
            run_names: List[str] = []
            try:
                for idx, spec in enumerate(req.specs, start=1):
                    run_name = sanitize_run_name(
                        f"cmp_{req.env_id.split('-')[0].lower()}_{spec.label}"
                    )
                    cfg = ExperimentConfig(
                        env_id=req.env_id,
                        algorithm=spec.algorithm,
                        exploration=spec.exploration,
                        reward_shaping=spec.reward_shaping,
                        episodes=req.episodes,
                        seed=req.seed,
                        is_slippery=req.is_slippery,
                        learning_rate=0.001 if spec.algorithm in {"dqn", "double_dqn"} else 0.15,
                        max_steps=SUPPORTED_ENVS[req.env_id]["max_steps"],
                        run_name=run_name,
                    )
                    yield f"data: {json.dumps({'type': 'sweep_step', 'index': idx, 'total': total, 'label': spec.label, 'run_name': run_name})}\n\n"
                    for ev in run_experiment_stream(cfg, RESULTS_DIR):
                        ev["sweep_label"] = spec.label
                        yield f"data: {json.dumps(ev)}\n\n"
                    run_names.append(run_name)
                yield f"data: {json.dumps({'type': 'sweep_completed', 'run_names': run_names})}\n\n"
            except Exception as exc:
                yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


app = create_app()
