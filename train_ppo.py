import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal

# -------------------------
# Hyperparameters
# -------------------------
ENV_NAME = "Pendulum-v1"
GAMMA = 0.99
LAMBDA = 0.95
CLIP_EPS = 0.2
LR = 3e-4
BATCH_SIZE = 64
EPOCHS = 10
TOTAL_STEPS = 60000   # more learning time
LR = 1e-4             # stable learning

# -------------------------
# Actor-Critic Network
# -------------------------
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh()
        )
        self.mean = nn.Linear(64, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        self.value = nn.Linear(64, 1)

    def forward(self, state):
        x = self.fc(state)
        return self.mean(x), torch.exp(self.log_std), self.value(x)

# -------------------------
# GAE Advantage
# -------------------------
def compute_gae(rewards, values, dones):
    advantages = []
    gae = 0
    values = values + [0]
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + GAMMA * values[t+1] * (1 - dones[t]) - values[t]
        gae = delta + GAMMA * LAMBDA * (1 - dones[t]) * gae
        advantages.insert(0, gae)
    return advantages

# -------------------------
# Training Loop
# -------------------------
env = gym.make(ENV_NAME)
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]

model = ActorCritic(state_dim, action_dim)
optimizer = optim.Adam(model.parameters(), lr=LR)

state, _ = env.reset()
memory = []
episode_reward = 0
episode_rewards = []

for step in range(TOTAL_STEPS):
    state_t = torch.FloatTensor(state)
    mean, std, value = model(state_t)
    dist = Normal(mean, std)
    action = dist.sample()
    log_prob = dist.log_prob(action).sum()

    next_state, reward, done, truncated, _ = env.step(action.detach().numpy())
    memory.append((state, action, log_prob, reward, value.item(), done))

    episode_reward += reward
    state = next_state

    if done or truncated:
        episode_rewards.append(episode_reward)
        episode_reward = 0
        state, _ = env.reset()

    if len(memory) >= BATCH_SIZE:
        states, actions, old_log_probs, rewards, values, dones = zip(*memory)
        advantages = compute_gae(list(rewards), list(values), list(dones))
        states = torch.tensor(states, dtype=torch.float32)
        actions = torch.tensor(actions, dtype=torch.float32)
        old_log_probs = torch.tensor(old_log_probs, dtype=torch.float32)

        advantages = torch.tensor(advantages, dtype=torch.float32)
        returns = advantages + torch.tensor(values, dtype=torch.float32)

        for _ in range(EPOCHS):
            mean, std, new_values = model(states)
            dist = Normal(mean, std)
            new_log_probs = dist.log_prob(actions).sum(axis=1)

            ratio = torch.exp(new_log_probs - old_log_probs)
            clipped_ratio = torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS)

            policy_loss = -torch.mean(torch.min(
                ratio * advantages,
                clipped_ratio * advantages
            ))
            value_loss = nn.MSELoss()(new_values.squeeze(), returns)

            loss = policy_loss + 0.5 * value_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        memory = []

env.close()

print("Training finished")
print("Average reward (last 10 episodes):",
      np.mean(episode_rewards[-10:]) if len(episode_rewards) >= 10 else "N/A")