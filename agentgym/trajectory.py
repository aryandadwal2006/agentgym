import json
import os
from pathlib import Path
from threading import Lock


class TrajectoryStore:
    def __init__(self, path=None):
        self.path = Path(path or os.getenv("AGENTGYM_TRAJECTORIES", "data/trajectories.jsonl"))
        self.lock = Lock()

    def append(self, episode):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock, self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(episode, separators=(",", ":")) + "\n")
