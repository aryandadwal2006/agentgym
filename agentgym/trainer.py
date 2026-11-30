import torch
from torch.distributions import Categorical

from agentgym.environment import ToolUseEnv
from agentgym.policy import Policy


def train(episodes=400, learning_rate=0.003, seed=7):
    torch.manual_seed(seed)
    env = ToolUseEnv()
    policy = Policy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
    losses = []

    for episode in range(episodes):
        observation, _ = env.reset(seed=seed + episode)
        log_probs = []
        rewards = []
        terminated = False
        truncated = False

        while not (terminated or truncated):
            state = torch.as_tensor(observation, dtype=torch.float32)
            distribution = Categorical(logits=policy(state))
            action = distribution.sample()
            observation, reward, terminated, truncated, _ = env.step(action.item())
            log_probs.append(distribution.log_prob(action))
            rewards.append(reward)

        returns = []
        total = 0.0
        for reward in reversed(rewards):
            total = reward + 0.98 * total
            returns.append(total)
        returns = torch.tensor(list(reversed(returns)), dtype=torch.float32)
        if returns.numel() > 1 and returns.std() > 1e-8:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        loss = torch.stack([-log_prob * value for log_prob, value in zip(log_probs, returns)]).sum()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))

    return policy, losses


if __name__ == "__main__":
    model, history = train()
    torch.save(model.state_dict(), "policy.pt")
    print({"episodes": len(history), "final_loss": history[-1]})
