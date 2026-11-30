from concurrent.futures import ThreadPoolExecutor

from agentgym.environment import ToolUseEnv
from agentgym.policy import select_action


def run_episode(policy, seed=0, max_steps=8, task=None):
    env = ToolUseEnv(max_steps=max_steps)
    options = {"task": task} if task else None
    observation, info = env.reset(seed=seed, options=options)
    total_reward = 0.0
    terminated = False
    truncated = False
    while not (terminated or truncated):
        action = select_action(policy, observation)
        observation, reward, terminated, truncated, step_info = env.step(action)
        total_reward += reward
    return {
        "task": info["task"],
        "return": total_reward,
        "success": terminated,
        "steps": len(env.trajectory),
        "trajectory": env.trajectory,
    }


def evaluate(policy, episodes=20, workers=1, max_steps=8):
    seeds = range(episodes)
    with ThreadPoolExecutor(max_workers=max(1, min(workers, episodes))) as pool:
        results = list(pool.map(
            lambda seed: run_episode(policy, seed=seed, max_steps=max_steps),
            seeds,
        ))
    return {
        "episodes": episodes,
        "success_rate": sum(result["success"] for result in results) / episodes,
        "mean_return": sum(result["return"] for result in results) / episodes,
        "results": results,
    }
