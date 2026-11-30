# AgentGym

A small framework for running tool-use tasks with Gymnasium environments, PyTorch policies, and a FastAPI interaction layer.

## Run

```bash
docker build -t agentgym .
docker run -p 8000:8000 agentgym
```

Or run locally:

```bash
pip install -r requirements.txt
uvicorn agentgym.api:app --reload
```

## API

- `POST /episodes` starts an episode. An optional JSON body can select a task: `{"task":"research"}`.
- `POST /episodes/{id}/step` advances the episode with `{"action":0}`.
- `POST /episodes/{id}/reset` resets an episode.
- `GET /episodes/{id}` returns its current state.
- `GET /health` reports service status.

Actions are `0=search`, `1=inspect`, `2=execute`, and `3=submit`. Completed episodes are appended to `data/trajectories.jsonl`.

## Python

```python
from agentgym import ToolUseEnv, Policy
from agentgym.runner import evaluate

env = ToolUseEnv()
observation, info = env.reset()
policy = Policy()
results = evaluate(policy, episodes=32, workers=4)
```

Train a small policy with `python -m agentgym.trainer`. The trained weights are saved to `policy.pt`.
