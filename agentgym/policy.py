import torch
from torch import nn
from torch.distributions import Categorical


class Policy(nn.Module):
    def __init__(self, observation_size=7, action_size=4, hidden_size=64):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, action_size),
        )

    def forward(self, observation):
        return self.network(observation)


def select_action(policy, observation, deterministic=False):
    state = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        logits = policy(state)
        if deterministic:
            return int(logits.argmax(dim=-1).item())
        return int(Categorical(logits=logits).sample().item())
