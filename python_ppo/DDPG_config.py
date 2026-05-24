class DDPGConfig:
    # DDPG Params
    DDPG_ACTOR_LR = 1e-4
    DDPG_CRITIC_LR = 1e-3
    DDPG_GAMMA = 0.99
    DDPG_TAU = 0.005  # Soft update
    DDPG_BUFFER_SIZE = 10000
    DDPG_BATCH_SIZE = 64
    DDPG_NOISE_STD = 0.2