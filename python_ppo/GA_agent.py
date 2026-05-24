import torch
import torch.nn as nn
import numpy as np
import copy
from env_config import EnvConfig
from GA_config import GAConfig


class Individual(nn.Module):
    def __init__(self, state_dim, num_servers, max_subtasks):
        super(Individual, self).__init__()
        self.max_subtasks = max_subtasks
        self.num_servers = num_servers
        self.fitness = -float('inf')

        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.Tanh(),
            nn.Linear(128, max_subtasks * num_servers)
        )

    def forward(self, state):
        x = self.net(state)
        return x.view(-1, self.max_subtasks, self.num_servers)


class GAAgent:
    def __init__(self):
        self.pop_size = GAConfig.GA_POPULATION_SIZE
        self.population = [
            Individual(EnvConfig.STATE_DIM, EnvConfig.NUM_SERVERS, EnvConfig.MAX_SUBTASKS_PER_TASK).to(EnvConfig.DEVICE)
            for _ in range(self.pop_size)]

        self.current_ind_idx = 0
        self.current_episode_reward = 0
        self.episodic_rewards = []

        # Helper to treat population as a sequence over episodes
        self.generation = 1

    def select_action(self, state, num_actual_subtasks):
        # Use current individual to select action
        individual = self.population[self.current_ind_idx]
        with torch.no_grad():
            logits = individual(state.to(EnvConfig.DEVICE))
            actions = logits.argmax(dim=2).squeeze(0).cpu().numpy()
        return actions, 0.0, 0.0

    # No buffer needed for GA
    def store_transition(self, state, action, reward, next_state, done):
        self.current_episode_reward += reward

    def add_to_buffer(self, *args):
        pass

    def update_policy(self, next_observation=None, done=None):
        # GA updates only happen at the end of a generation
        pass

    def end_episode(self):
        # Assign fitness to current individual
        self.population[self.current_ind_idx].fitness = self.current_episode_reward
        self.episodic_rewards.append(self.current_episode_reward)
        print(f"GA Gen {self.generation} | Ind {self.current_ind_idx} | Fitness: {self.current_episode_reward:.2f}")

        self.current_episode_reward = 0
        self.current_ind_idx += 1

        # Check if generation is complete
        if self.current_ind_idx >= self.pop_size:
            self.evolve()
            self.current_ind_idx = 0
            self.generation += 1
            print(f"--- Generation {self.generation} Start ---")

    def evolve(self):
        # Sort by fitness (descending)
        sorted_pop = sorted(self.population, key=lambda x: x.fitness, reverse=True)

        new_pop = []
        # Elitism
        new_pop.extend(copy.deepcopy(sorted_pop[:GAConfig.GA_ELITISM]))

        # Crossover and Mutation
        while len(new_pop) < self.pop_size:
            parent1, parent2 = np.random.choice(sorted_pop[:self.pop_size // 2], 2, replace=False)
            child = self.crossover(parent1, parent2)
            self.mutate(child)
            new_pop.append(child)

        self.population = new_pop
        print("Population Evolved.")

    def crossover(self, p1, p2):
        child = Individual(EnvConfig.STATE_DIM, EnvConfig.NUM_SERVERS, EnvConfig.MAX_SUBTASKS_PER_TASK).to(
            EnvConfig.DEVICE)
        p1_dict = p1.state_dict()
        p2_dict = p2.state_dict()
        child_dict = child.state_dict()

        for key in p1_dict:
            if np.random.rand() > 0.5:
                child_dict[key] = copy.deepcopy(p1_dict[key])
            else:
                child_dict[key] = copy.deepcopy(p2_dict[key])

        child.load_state_dict(child_dict)
        return child

    def mutate(self, individual):
        ind_dict = individual.state_dict()
        for key in ind_dict:
            if np.random.rand() < GAConfig.GA_MUTATION_RATE:
                noise = torch.randn_like(ind_dict[key]) * GAConfig.GA_MUTATION_SCALE
                ind_dict[key] += noise
        individual.load_state_dict(ind_dict)

    def save_model(self, path):
        # Save best individual
        best_ind = max(self.population, key=lambda x: x.fitness)
        torch.save(best_ind.state_dict(), path)

    def load_model(self, path):
        # Load into all individuals (restart from best)
        state_dict = torch.load(path)
        for ind in self.population:
            ind.load_state_dict(state_dict)