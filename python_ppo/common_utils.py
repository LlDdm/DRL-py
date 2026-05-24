import numpy as np
import torch
from sympy import flatten

from env_config import EnvConfig


class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.ptr = 0
        self.size = 0

        self.state_dim = EnvConfig.STATE_DIM
        # 修正：DQN 的动作维度是固定的子任务数
        self.subtask_dim = EnvConfig.MAX_SUBTASKS_PER_TASK
        # DDPG 的连续动作维度是 subtasks * servers
        self.ddpg_action_dim = EnvConfig.MAX_SUBTASKS_PER_TASK * EnvConfig.NUM_SERVERS

        self.states = np.zeros((capacity, self.state_dim), dtype=np.float32)
        # 统一取最大动作长度空间
        self.actions = np.zeros((capacity, self.ddpg_action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_states = np.zeros((capacity, self.state_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)

    def add(self, state, action, reward, next_state, done):
        self.states[self.ptr] = state.flatten()

        # 关键修正：只填充传入动作的实际长度，其余保持 0
        flat_action = action.flatten()
        self.actions[self.ptr, :len(flat_action)] = flat_action

        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state.flatten()
        self.dones[self.ptr] = done
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        ind = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.FloatTensor(self.states[ind]).to(EnvConfig.DEVICE),
            torch.FloatTensor(self.actions[ind]).to(EnvConfig.DEVICE),
            torch.FloatTensor(self.rewards[ind]).to(EnvConfig.DEVICE),
            torch.FloatTensor(self.next_states[ind]).to(EnvConfig.DEVICE),
            torch.FloatTensor(self.dones[ind]).to(EnvConfig.DEVICE)
        )