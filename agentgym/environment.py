from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces


@dataclass(frozen=True)
class Task:
    name: str
    steps: tuple[str, ...]


@dataclass
class RewardConfig:
    progress: float = 0.2
    completion: float = 1.0
    invalid_action: float = -0.1
    step_cost: float = -0.01


class ToolUseEnv(gym.Env):
    actions = ("search", "inspect", "execute", "submit")
    default_tasks = (
        Task("research", ("search", "inspect", "submit")),
        Task("browser", ("search", "execute", "submit")),
        Task("data", ("inspect", "execute", "submit")),
    )

    def __init__(self, tasks=None, rewards=None, max_steps=8):
        super().__init__()
        self.tasks = tuple(tasks or self.default_tasks)
        self.rewards = rewards or RewardConfig()
        self.max_steps = max_steps
        self.action_space = spaces.Discrete(len(self.actions))
        self.observation_space = spaces.Box(0.0, 1.0, shape=(3 + len(self.actions),), dtype=np.float32)
        self.task = self.tasks[0]
        self.progress = 0
        self.steps_taken = 0
        self.last_success = 0.0
        self.trajectory = []
        self.finished = False

    def _observation(self):
        expected = np.zeros(len(self.actions), dtype=np.float32)
        if not self.finished:
            expected[self.actions.index(self.task.steps[self.progress])] = 1.0
        state = np.array([
            self.progress / len(self.task.steps),
            max(0, self.max_steps - self.steps_taken) / self.max_steps,
            self.last_success,
        ], dtype=np.float32)
        return np.concatenate((state, expected))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        requested = options.get("task")
        if requested is None:
            self.task = self.tasks[int(self.np_random.integers(len(self.tasks)))]
        else:
            matches = [task for task in self.tasks if task.name == requested]
            if not matches:
                raise ValueError(f"Unknown task: {requested}")
            self.task = matches[0]
        self.progress = 0
        self.steps_taken = 0
        self.last_success = 0.0
        self.trajectory = []
        self.finished = False
        return self._observation(), {"task": self.task.name, "goal": list(self.task.steps)}

    def step(self, action):
        if self.finished:
            raise RuntimeError("Episode is finished")
        action = int(action)
        action_name = self.actions[action] if 0 <= action < len(self.actions) else "invalid"
        expected = self.task.steps[self.progress]
        success = action_name == expected
        reward = self.rewards.step_cost
        if success:
            self.progress += 1
            reward += self.rewards.progress
        else:
            reward += self.rewards.invalid_action
        self.steps_taken += 1
        terminated = self.progress == len(self.task.steps)
        if terminated:
            reward += self.rewards.completion
        truncated = not terminated and self.steps_taken >= self.max_steps
        self.finished = terminated or truncated
        self.last_success = float(success)
        record = {
            "step": self.steps_taken,
            "action": action_name,
            "expected": expected,
            "success": success,
            "reward": reward,
            "progress": self.progress,
        }
        self.trajectory.append(record)
        info = {
            "task": self.task.name,
            "success": success,
            "completed": terminated,
            "expected_action": expected,
            "progress": self.progress,
        }
        return self._observation(), float(reward), terminated, truncated, info
