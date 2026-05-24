import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from env_config import EnvConfig
from common_utils import ReplayBuffer
from DDPG_config import DDPGConfig


class Actor(nn.Module):
    def __init__(self, state_dim, num_servers, max_subtasks):
        super(Actor, self).__init__()
        self.max_subtasks = max_subtasks
        self.num_servers = num_servers

        self.net = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, max_subtasks * num_servers)
        )

    def forward(self, state):
        x = self.net(state)
        x = x.view(-1, self.max_subtasks, self.num_servers)
        return torch.tanh(x)  # Output range [-1, 1] for stability in DDPG


class Critic(nn.Module):
    def __init__(self, state_dim, num_servers, max_subtasks):
        super(Critic, self).__init__()
        # Critic takes State + Action (Continuous embedding)
        action_dim = max_subtasks * num_servers

        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, state, action):
        # Flatten action for Critic input
        action = action.view(action.size(0), -1)
        x = torch.cat([state, action], dim=1)
        return self.net(x)


class DDPGAgent:
    def __init__(self):
        self.num_servers = EnvConfig.NUM_SERVERS
        self.max_subtasks = EnvConfig.MAX_SUBTASKS_PER_TASK

        self.actor = Actor(EnvConfig.STATE_DIM, self.num_servers, self.max_subtasks).to(EnvConfig.DEVICE)
        self.actor_target = Actor(EnvConfig.STATE_DIM, self.num_servers, self.max_subtasks).to(EnvConfig.DEVICE)
        self.actor_target.load_state_dict(self.actor.state_dict())

        self.critic = Critic(EnvConfig.STATE_DIM, self.num_servers, self.max_subtasks).to(EnvConfig.DEVICE)
        self.critic_target = Critic(EnvConfig.STATE_DIM, self.num_servers, self.max_subtasks).to(EnvConfig.DEVICE)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=DDPGConfig.DDPG_ACTOR_LR)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=DDPGConfig.DDPG_CRITIC_LR)

        self.buffer = ReplayBuffer(DDPGConfig.DDPG_BUFFER_SIZE)
        self.episodic_rewards = []
        self.current_episode_reward = 0

        # Internal storage for the continuous action used in the current step
        self.last_continuous_action = None

    def select_action(self, state, num_actual_subtasks):
        state = state.to(EnvConfig.DEVICE)
        with torch.no_grad():
            continuous_action = self.actor(state).cpu().numpy().squeeze(0)  # (Subtasks, Servers)

        # Add Noise for exploration
        noise = np.random.normal(0, DDPGConfig.DDPG_NOISE_STD, size=continuous_action.shape)
        noisy_action = continuous_action + noise

        self.last_continuous_action = noisy_action  # Store for Replay Buffer

        # Convert to Discrete for Java Environment
        discrete_action = np.argmax(noisy_action, axis=1)

        return discrete_action, 0.0, 0.0

    def store_transition(self, state, discrete_action, reward, next_state, done):
        # We store the Continuous action (with noise) that generated the discrete choice
        # Flatten the (Subtask, Server) matrix to store in buffer
        flat_action = self.last_continuous_action.flatten()
        self.buffer.add(state, flat_action, reward, next_state, done)
        self.current_episode_reward += reward

    def update_policy(self, next_observation=None, done=None):
        if self.buffer.size < DDPGConfig.DDPG_BATCH_SIZE:
            return

        states, actions, rewards, next_states, dones = self.buffer.sample(DDPGConfig.DDPG_BATCH_SIZE)

        # Reshape action from buffer back to (Batch, Subtasks, Servers) for Actor/Critic
        actions = actions.view(-1, self.max_subtasks, self.num_servers)

        # ----------------------
        # Update Critic
        # ----------------------
        with torch.no_grad():
            next_actions = self.actor_target(next_states)
            target_q = self.critic_target(next_states, next_actions)
            target_q = rewards + (1 - dones) * DDPGConfig.DDPG_GAMMA * target_q

        current_q = self.critic(states, actions)
        critic_loss = nn.MSELoss()(current_q, target_q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # ----------------------
        # Update Actor
        # ----------------------
        pred_actions = self.actor(states)
        # We want to maximize Q, so minimize -Q
        actor_loss = -self.critic(states, pred_actions).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # ----------------------
        # Soft Updates
        # ----------------------
        self.soft_update(self.critic, self.critic_target, DDPGConfig.DDPG_TAU)
        self.soft_update(self.actor, self.actor_target, DDPGConfig.DDPG_TAU)

    def soft_update(self, local_model, target_model, tau):
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(tau * local_param.data + (1.0 - tau) * target_param.data)

    def end_episode(self):
        self.episodic_rewards.append(self.current_episode_reward)
        self.current_episode_reward = 0

    def save_model(self, path):
        torch.save(self.actor.state_dict(), path)

    def load_model(self, path):
        self.actor.load_state_dict(torch.load(path))