import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from env_config import EnvConfig
from common_utils import ReplayBuffer
from DQNAndDDQN_config import DQNAndDDQNConfig


class QNetwork(nn.Module):
    def __init__(self, state_dim, num_servers, max_subtasks):
        super(QNetwork, self).__init__()
        self.num_servers = num_servers
        self.max_subtasks = max_subtasks

        self.fc = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, max_subtasks * num_servers)  # Output Q-values for all potential subtask-server pairs
        )

    def forward(self, state):
        x = self.fc(state)
        # Reshape to (batch, subtasks, servers)
        return x.view(-1, self.max_subtasks, self.num_servers)


class DQNAgent:
    def __init__(self, double_dqn=False):
        self.double_dqn = double_dqn
        self.num_servers = EnvConfig.NUM_SERVERS
        self.max_subtasks = EnvConfig.MAX_SUBTASKS_PER_TASK

        self.policy_net = QNetwork(EnvConfig.STATE_DIM, self.num_servers, self.max_subtasks).to(EnvConfig.DEVICE)
        self.target_net = QNetwork(EnvConfig.STATE_DIM, self.num_servers, self.max_subtasks).to(EnvConfig.DEVICE)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=DQNAndDDQNConfig.DQN_LR)
        self.buffer = ReplayBuffer(DQNAndDDQNConfig.DQN_BUFFER_SIZE)

        self.steps_done = 0
        self.episodic_rewards = []
        self.current_episode_reward = 0

    def select_action(self, state, num_actual_subtasks):
        # Epsilon-Greedy Strategy
        epsilon = DQNAndDDQNConfig.DQN_EPSILON_END + (DQNAndDDQNConfig.DQN_EPSILON_START - DQNAndDDQNConfig.DQN_EPSILON_END) * \
                  np.exp(-1. * self.steps_done / DQNAndDDQNConfig.DQN_EPSILON_DECAY)
        self.steps_done += 1

        state_tensor = state.to(EnvConfig.DEVICE)

        if random.random() > epsilon:
            with torch.no_grad():
                q_values = self.policy_net(state_tensor)  # (1, max_subtasks, num_servers)
                # Select max Q-value index for each subtask
                actions = q_values.argmax(dim=2).squeeze(0).cpu().numpy()
        else:
            # Random action
            actions = np.random.randint(0, self.num_servers, size=self.max_subtasks)

        # Log prob and value are place holders for DQN to match Main loop interface
        return actions, 0.0, 0.0

    def add_to_buffer(self, state, action, reward, done, log_prob, value):
        # We need next_state for DQN, but the main loop logic in your provided code
        # processes next_state in the *next* iteration or *after* logic.
        # NOTE: The provided Main Loop logic calls `add_to_buffer` with `observation`.
        # However, DQN needs (S, A, R, S', Done).
        # We will handle the "Next State" buffering logic slightly differently or assume
        # the Main loop passes the correct transition.
        # *Adaptation*: We will store S, A, R, Done first. The `update_policy` needs S'.
        # Since the provided main loop structure is strict, we assume `agent.update_policy`
        # is called with `next_observation`.
        pass

        # Standardizing Interface: We add specific store method for DQN called in Main

    def store_transition(self, state, action, reward, next_state, done):
        self.buffer.add(state, action.astype(np.float32), reward, next_state, done)
        self.current_episode_reward += reward

    def update_policy(self, next_observation=None, done=None):
        if self.buffer.size < DQNAndDDQNConfig.DQN_BATCH_SIZE:
            return

        states, all_actions, rewards, next_states, dones = self.buffer.sample(DQNAndDDQNConfig.DQN_BATCH_SIZE)

        # 关键修正：从 35 列中切出前 5 列（子任务对应的离散服务器 ID）
        actions = all_actions[:, :self.max_subtasks].long()  # 形状变为 [64, 5]

        # 计算当前 Q 值
        q_values = self.policy_net(states)  # [64, 5, 7]

        # gather 现在会匹配：在维度 2 (servers) 上根据 actions [64, 5, 1] 采样
        # 维度 1 (subtasks) 的 5 现在和 q_values 的 5 完全对齐
        current_q_all = q_values.gather(2, actions.unsqueeze(2)).squeeze(2)  # [64, 5]

        # 对 5 个子任务的 Q 值取平均或求和，得到该步动作的总价值
        current_q = current_q_all.mean(dim=1, keepdim=True)  # [64, 1]

        # 计算目标 Q 值
        with torch.no_grad():
            if self.double_dqn:
                # DDQN: 用 Policy Net 选动作
                next_actions_indices = self.policy_net(next_states).argmax(dim=2).unsqueeze(2)
                # 用 Target Net 算分
                next_q_values = self.target_net(next_states).gather(2, next_actions_indices).squeeze(2)
            else:
                # DQN: 直接取 Target Net 的最大值
                next_q_values = self.target_net(next_states).max(dim=2)[0]

            next_q_value = next_q_values.mean(dim=1, keepdim=True)
            target_q = rewards + (1 - dones) * DQNAndDDQNConfig.DQN_GAMMA * next_q_value

        loss = nn.MSELoss()(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Update Target Net
        if self.steps_done % DQNAndDDQNConfig.DQN_TARGET_UPDATE_FREQ == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

    def end_episode(self):
        self.episodic_rewards.append(self.current_episode_reward)
        self.current_episode_reward = 0

    def save_model(self, path):
        torch.save(self.policy_net.state_dict(), path)

    def load_model(self, path):
        self.policy_net.load_state_dict(torch.load(path))

class DDQNAgent(DQNAgent):
    def __init__(self):
        super().__init__(double_dqn=True)