from dataclasses import dataclass
from threading import RLock
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from agentgym.environment import ToolUseEnv
from agentgym.trajectory import TrajectoryStore


class EpisodeRequest(BaseModel):
    task: str | None = None


class ActionRequest(BaseModel):
    action: int


@dataclass
class Episode:
    env: ToolUseEnv
    observation: object
    info: dict


app = FastAPI(title="AgentGym", version="0.1.0")
store = TrajectoryStore()
episodes = {}
lock = RLock()


def get_episode(episode_id):
    episode = episodes.get(episode_id)
    if episode is None:
        raise HTTPException(status_code=404, detail="Episode not found")
    return episode


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/episodes")
def create_episode(request: EpisodeRequest | None = None):
    env = ToolUseEnv()
    try:
        observation, info = env.reset(options={"task": request.task} if request and request.task else None)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    episode_id = str(uuid4())
    with lock:
        episodes[episode_id] = Episode(env, observation, info)
    return {
        "episode_id": episode_id,
        "observation": observation.tolist(),
        "task": info["task"],
        "goal": info["goal"],
    }


@app.get("/episodes/{episode_id}")
def episode_state(episode_id: str):
    episode = get_episode(episode_id)
    return {
        "episode_id": episode_id,
        "observation": episode.observation.tolist(),
        "task": episode.info["task"],
        "trajectory": episode.env.trajectory,
        "finished": episode.env.finished,
    }


@app.post("/episodes/{episode_id}/step")
def step_episode(episode_id: str, request: ActionRequest):
    episode = get_episode(episode_id)
    try:
        observation, reward, terminated, truncated, info = episode.env.step(request.action)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    episode.observation = observation
    if terminated or truncated:
        store.append({
            "episode_id": episode_id,
            "task": episode.info["task"],
            "success": terminated,
            "return": sum(item["reward"] for item in episode.env.trajectory),
            "trajectory": episode.env.trajectory,
        })
    return {
        "observation": observation.tolist(),
        "reward": reward,
        "terminated": terminated,
        "truncated": truncated,
        "info": info,
    }


@app.post("/episodes/{episode_id}/reset")
def reset_episode(episode_id: str, request: EpisodeRequest | None = None):
    episode = get_episode(episode_id)
    try:
        observation, info = episode.env.reset(options={"task": request.task} if request and request.task else None)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    episode.observation = observation
    episode.info = info
    return {
        "observation": observation.tolist(),
        "task": info["task"],
        "goal": info["goal"],
    }
