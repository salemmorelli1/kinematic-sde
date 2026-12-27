"""Read-only HTTP snapshots and paced WebSocket playback."""

import asyncio
import json
from functools import lru_cache
from typing import Annotated

import uvicorn
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from .analysis import Point, analyze
from .config import CAL_SEEDS, DEFAULT, DEMO_SEED, ROOT, STEPS, Profile
from .simulation import simulate


class Run(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    profile: Profile
    seed: int
    particles: int
    horizon: int
    frames: tuple[Point, ...] = Field(min_length=STEPS + 1, max_length=STEPS + 1)


def results() -> dict[str, object]:
    return dict(json.loads((ROOT / "configs/results.json").read_text(encoding="utf-8")))


@lru_cache(maxsize=8)
def make_run(profile: Profile, seed: int = DEMO_SEED) -> Run:
    if seed in CAL_SEEDS:
        raise ValueError("Reserved calibration seed")
    trial = simulate(profile, seed)
    return Run(
        profile=profile,
        seed=seed,
        particles=DEFAULT.particles,
        horizon=trial.clock[-1] // 1000,
        frames=tuple(analyze(trial, display=True)),
    )


app = FastAPI(
    title="Kinematic SDE",
    version="0.1.0",
    description="Synthetic vibration bench. Units are mm and seconds.",
)
app.mount("/assets", StaticFiles(directory=ROOT / "static"), name="assets")


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    return FileResponse(ROOT / "static/index.html")


@app.get("/healthz")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/benchmark")
def benchmark() -> dict[str, object]:
    return results()


Seed = Annotated[int, Query(ge=0, le=2**31 - 1)]


@app.get("/api/runs/{profile}")
def snapshot(profile: Profile, seed: Seed = DEMO_SEED) -> Run:
    if seed in CAL_SEEDS:
        raise HTTPException(422, "Reserved calibration seed. Choose a different seed.")
    return make_run(profile, seed)


frame_codec = TypeAdapter(Point)


@app.websocket("/ws/{profile}")
async def stream(
    websocket: WebSocket,
    profile: Profile,
    seed: Seed = DEMO_SEED,
    speed: Annotated[float, Query(ge=0.5, le=100)] = 10.0,
    start: Annotated[int, Query(ge=0, le=STEPS)] = 0,
) -> None:
    if seed in CAL_SEEDS:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    try:
        run = await run_in_threadpool(make_run, profile, seed)
        last = run.frames[start].time
        for frame in run.frames[start:]:
            await asyncio.sleep((frame.time - last) / speed)
            await websocket.send_text(frame_codec.dump_json(frame).decode())
            last = frame.time
        await websocket.close()
    except WebSocketDisconnect:
        return


def serve() -> None:
    uvicorn.run(app, host="127.0.0.1", port=8001)
