import torch

class PPOConfig:
    # NUM_SERVERS = 7
    # MAX_SUBTASKS_PER_TASK = 5  # 与Java端保持一致
    # MIN_LOCATION_RANGE = -15
    # MAX_LOCATION_RANGE = 15
    # MIN_TASKSIZE = 0
    # MAX_TASKSIZE = 1.8
    # MIN_TRASIZE = 0
    # MAX_TRASIZE = 5*MAX_SUBTASKS_PER_TASK
    # MIN_DEVICEMIP = 0.5
    # MAX_DEVICEMIP = 4.0
    # MIN_AVTIMRANGE = 0
    # MAX_AVTIMRANGE = 8000
    # MAX_NETWORK = 26
    # MIN_NETWORK = 0
    #
    # # Environment Parameters
    # STATE_DIM = int(3*MAX_SUBTASKS_PER_TASK + MAX_SUBTASKS_PER_TASK*(MAX_SUBTASKS_PER_TASK-1)/2 + NUM_SERVERS*2 + NUM_SERVERS*NUM_SERVERS + MAX_SUBTASKS_PER_TASK*2)  # 这是一个占位符，需要根据实际状态的展平大小来确定
    #                     # 假设最大6个子任务 * (subtask_cycles + server_id_assigned + status)
    #                     # + 4*4 依赖矩阵 + 10 服务器处理能力 + 10 队列长度 + 10*10 通信速率 + 1 平均完成时间
    #                     # 实际计算：(MAX_SUBTASKS_PER_TASK * 2) + (MAX_SUBTASKS_PER_TASK * MAX_SUBTASKS_PER_TASK) + NUM_SERVERS + NUM_SERVERS + (NUM_SERVERS*NUM_SERVERS) + 1
    #                     # 比如： (4 * 2) + (4*4) + 10 + 10 + (10*10) + 1 = 8 + 16 + 10 + 10 + 100 + 1 = 145. 我们可以留一些余量。
    #                     # 我们会在 utils.py 中准确计算这个值。

    # PPO Hyperparameters
    GAMMA = 0.99                # 折扣因子
    GAE_LAMBDA = 0.95           # GAE参数
    CLIP_EPSILON = 0.2          # 截断参数
    PPO_EPOCHS = 10             # 策略更新的迭代次数
    BATCH_SIZE = 64             # 训练批次大小 (对于PPO，这通常是用于更新网络的数据批次大小)
    N_STEPS_PER_UPDATE = 1024   # 每个迭代的经验收集步数 (在收集这么多经验后进行一次PPO更新)
    ENTROPY_COEFF = 0.01        # 熵系数
    ACTOR_LR = 3e-4             # Actor网络学习率
    CRITIC_LR = 1e-3            # Critic网络学习率

    # # Training Parameters
    # TOTAL_EPISODES = 1000
    # MAX_TIMESTEPS_PER_EPISODE = 1000 # 每个episode的最大时隙数
    # LOG_INTERVAL = 10               # 每多少次训练打印一次日志
    # SAVE_MODEL_INTERVAL = 50       # 每多少次训练保存一次模型

    # Communication Parameters
    # HOST = '127.0.0.1'
    # PORT = 6006

    # DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
