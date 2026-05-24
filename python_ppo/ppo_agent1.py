import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
from ppo_config import PPOConfig
from env_config import EnvConfig


class ActorCritic(nn.Module):
    def __init__(self, state_dim, num_servers, max_subtasks):
        super(ActorCritic, self).__init__()

        self.num_servers = num_servers
        self.max_subtasks = max_subtasks

        # Actor Network (Policy)
        # Output is logits for each subtask's server assignment
        # For each of MAX_SUBTASKS_PER_TASK, we need NUM_SERVERS logits
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, max_subtasks * num_servers)
        )

        # Critic Network (Value Function)
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)  # Outputs a single value estimate
        )

    def forward(self, state):
        raise NotImplementedError

    def get_action(self, state, num_actual_subtasks):
        """
        根据当前状态，生成动作和其log概率。
        num_actual_subtasks 用于处理不同任务的子任务数量。
        """
        # Get logits from actor network
        actor_logits = self.actor(state)  # Shape: (batch_size, max_subtasks * num_servers)

        # Reshape logits to (batch_size, max_subtasks, num_servers)
        actor_logits = actor_logits.view(-1, self.max_subtasks, self.num_servers)

        # For subtasks that don't exist in the current task, we should mask their probabilities.
        # This can be done by setting logits to a very small number for non-existent subtasks,
        # or by directly ignoring them in the Categorical distribution selection.
        # For simplicity, we assume action will only be taken for num_actual_subtasks.
        # The sampling loop in PPO will only consider the first `num_actual_subtasks`.

        actions = []
        log_probs = []
        batch_size = actor_logits.shape[0]

        for i in range(self.max_subtasks):  # 使用 max_subtasks 而不是 num_actual_subtasks
            if i < num_actual_subtasks:
                dist = Categorical(logits=actor_logits[:, i, :])
                action_i = dist.sample()  # Sample server ID for subtask i
                actions.append(action_i)
                log_probs.append(dist.log_prob(action_i))
            else:  # 如果没有子任务，填充零或其他
                # 使用 pre-obtained 的 batch_size 来创建零张量
                # action_i 默认应该是 (batch_size,) 形状的张量
                actions.append(torch.zeros(batch_size, dtype=torch.long, device=actor_logits.device))
                # log_prob为0意味着概率为1。为了保持维度一致性，也填充 (batch_size,) 的零张量
                log_probs.append(torch.zeros(batch_size, dtype=torch.float32, device=actor_logits.device))

        # Stack actions and log_probs, then flatten if needed for storage
        # Actions will be [server_id_0, server_id_1, ...]
        actions_tensor = torch.stack(actions, dim=1).squeeze(0)  # (1, num_actual_subtasks) -> (num_actual_subtasks,)
        log_probs_tensor = torch.stack(log_probs, dim=1).sum(dim=1).squeeze(0)  # Sum log_probs for joint action

        return actions_tensor.cpu().numpy(), log_probs_tensor.item()  # Return numpy array for action

    def evaluate_action(self, state, action):
        """
        评估给定状态下动作的log概率和状态价值。
        action 是一个批次中的所有子任务的服务器分配。
        """
        actor_logits = self.actor(state)
        actor_logits = actor_logits.view(-1, self.max_subtasks, self.num_servers)

        all_log_probs = []
        for i in range(action.shape[1]):  # Iterate over subtasks
            dist = Categorical(logits=actor_logits[:, i, :])
            # Select the log_prob for the chosen server for this subtask
            all_log_probs.append(dist.log_prob(action[:, i]))

        # Sum the log probabilities for the combined action of all subtasks
        log_prob = torch.stack(all_log_probs, dim=1).sum(dim=1)
        entropy = -torch.stack([Categorical(logits=actor_logits[:, i, :]).entropy() for i in range(action.shape[1])],
                               dim=1).sum(dim=1)

        value = self.critic(state)
        return log_prob, value, entropy


class PPOBuffer:
    def __init__(self, n_steps, gamma, gae_lambda):
        self.n_steps = n_steps
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []
        self.ptr = 0

    def add(self, state, action, reward, done, log_prob, value):
        self.states.append(state.squeeze(0))  # Remove batch dim
        self.actions.append(torch.tensor(action, dtype=torch.long))  # Convert numpy array to tensor
        self.rewards.append(reward)
        self.dones.append(done)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.ptr += 1

    def clear(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []
        self.ptr = 0

    def get_batch(self, next_value, next_done):
        # Convert lists to tensors
        states = torch.stack(self.states)
        actions = torch.stack(self.actions)
        rewards = torch.tensor(self.rewards, dtype=torch.float)
        dones = torch.tensor(self.dones, dtype=torch.float)
        log_probs = torch.tensor(self.log_probs, dtype=torch.float)
        values = torch.tensor(self.values, dtype=torch.float)

        # Compute GAE and Returns
        advantages = torch.zeros_like(rewards)
        returns = torch.zeros_like(rewards)

        # If next_done, next_value is 0.
        last_gae_lambda = 0
        for t in reversed(range(self.ptr)):
            if t == self.ptr - 1:
                next_val = next_value if not next_done else 0
                next_non_terminal = 1.0 - next_done
            else:
                next_val = values[t + 1]
                next_non_terminal = 1.0 - dones[t + 1]

            delta = rewards[t] + self.gamma * next_val * next_non_terminal - values[t]
            last_gae_lambda = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae_lambda
            advantages[t] = last_gae_lambda

        returns = advantages + values

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        self.clear()  # Clear buffer after getting a batch
        return states, actions, rewards, dones, log_probs, values, advantages, returns


class PPO1Agent:
    def __init__(self):
        self.actor_critic = ActorCritic(
            EnvConfig.STATE_DIM,
            EnvConfig.NUM_SERVERS,
            EnvConfig.MAX_SUBTASKS_PER_TASK
        ).to(EnvConfig.DEVICE)
        self.optimizer = optim.Adam([
            {'params': self.actor_critic.actor.parameters(), 'lr': PPOConfig.ACTOR_LR},
            {'params': self.actor_critic.critic.parameters(), 'lr': PPOConfig.CRITIC_LR}
        ])

        self.buffer = PPOBuffer(
            PPOConfig.N_STEPS_PER_UPDATE,
            PPOConfig.GAMMA,
            PPOConfig.GAE_LAMBDA
        )
        self.current_step_in_episode = 0

        # For tracking performance
        self.episodic_rewards = []
        self.current_episode_reward = 0

    def select_action(self, state_tensor, num_actual_subtasks):
        """
        根据当前状态选择动作。
        返回动作 (numpy array), log_prob (float), value (float)。
        """
        state_tensor = state_tensor.to(EnvConfig.DEVICE)
        with torch.no_grad():
            action, log_prob = self.actor_critic.get_action(state_tensor, num_actual_subtasks)
            value = self.actor_critic.critic(state_tensor).item()  # Get scalar value
        return action, log_prob, value

    def add_to_buffer(self, state, action, reward, done, log_prob, value):
        self.buffer.add(state, action, reward, done, log_prob, value)
        self.current_episode_reward += reward
        self.current_step_in_episode += 1

    def update_policy(self, next_state_tensor, next_done):
        """
        根据收集到的经验更新策略。
        """
        next_state_tensor = next_state_tensor.to(EnvConfig.DEVICE)
        with torch.no_grad():
            next_value = self.actor_critic.critic(next_state_tensor).item()

        states, actions, rewards, dones, old_log_probs, old_values, advantages, returns = \
            self.buffer.get_batch(next_value, next_done)

        # Move to device
        states = states.to(EnvConfig.DEVICE)
        actions = actions.to(EnvConfig.DEVICE)
        old_log_probs = old_log_probs.to(EnvConfig.DEVICE)
        returns = returns.to(EnvConfig.DEVICE)
        advantages = advantages.to(EnvConfig.DEVICE)

        for _ in range(PPOConfig.PPO_EPOCHS):
            # Randomly sample mini-batches from the collected experience
            # For simplicity here, we'll use the whole batch, but for large N_STEPS_PER_UPDATE,
            # you'd typically split into mini-batches.

            # Evaluate current policy
            log_probs, values, entropy = self.actor_critic.evaluate_action(states, actions)

            # Policy Loss (Actor Loss)
            ratios = torch.exp(log_probs - old_log_probs.detach())
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - PPOConfig.CLIP_EPSILON, 1 + PPOConfig.CLIP_EPSILON) * advantages
            actor_loss = -torch.min(surr1, surr2).mean() - PPOConfig.ENTROPY_COEFF * entropy.mean()

            # Value Loss (Critic Loss)
            critic_loss = nn.MSELoss()(values.squeeze(1), returns)

            # Total Loss
            loss = actor_loss + 0.5 * critic_loss

            # Update networks
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        print(f"Policy Updated! Actor Loss: {actor_loss.item():.4f}, Critic Loss: {critic_loss.item():.4f}")

    def end_episode(self):
        self.episodic_rewards.append(self.current_episode_reward)
        self.current_episode_reward = 0
        self.current_step_in_episode = 0

    def save_model(self, path):
        torch.save(self.actor_critic.state_dict(), path)
        print(f"Model saved to {path}")

    def load_model(self, path):
        self.actor_critic.load_state_dict(torch.load(path, map_location=EnvConfig.DEVICE))
        print(f"Model loaded from {path}")

