import json
import torch
import numpy as np
from ipywidgets.embed import dependency_state
from sympy.codegen.cnodes import sizeof

from ppo_config import PPOConfig
from env_config import EnvConfig

def send_json_data(sock, data):
    """
    通过socket发送JSON数据。
    """
    try:
        json_str = json.dumps(data)
        sock.sendall(f"{json_str}\n".encode('utf-8')) # 使用换行符作为消息结束标志
    except Exception as e:
        print(f"Error sending data: {e}")
        raise

def receive_json_data(sock):
    """
    通过socket接收JSON数据。
    """
    buffer = ""
    while True:
        try:
            chunk = sock.recv(4096).decode('utf-8')
            if not chunk:
                print("Client disconnected or no data received.")
                return None
            buffer += chunk
            if '\n' in buffer:
                message, buffer = buffer.split('\n', 1)
                return json.loads(message)
        except json.JSONDecodeError as e:
            print(f"JSON decoding error: {e}, received: {buffer}")
            # Consider more robust error handling, e.g., dropping corrupted buffer
            buffer = "" # Clear buffer to prevent continuous errors on bad data
        except Exception as e:
            print(f"Error receiving data: {e}")
            raise


def process_state(state_data):
    """
    将Java端发送的结构化状态数据转换为PPO网络可接受的扁平化张量。
    同时计算 PPOConfig.STATE_DIM 的实际值。
    """

    #1. action距离
    diff = np.array(state_data.get('diff', [[0.0] * 2 for _ in range(EnvConfig.MAX_SUBTASKS_PER_TASK)])).flatten()
    r =  EnvConfig.MAX_LOCATION_RANGE-EnvConfig.MIN_LOCATION_RANGE
    diff = np.where(
        r ==0,
        0,
        (diff - EnvConfig.MIN_LOCATION_RANGE) / r
    )
    # 2. 任务依赖矩阵
    dependency_matrix = np.array(state_data.get('depMatrix', [0] * int(EnvConfig.MAX_SUBTASKS_PER_TASK * (EnvConfig.MAX_SUBTASKS_PER_TASK - 1) / 2)))

    # 3. 子任务属性矩阵 (填充到 MAX_SUBTASKS_PER_TASK * 2 + MAX_SUBTASKS_PER_TASK*1)
    task_tra_size = np.zeros((EnvConfig.MAX_SUBTASKS_PER_TASK, 2))
    task_size = np.zeros((EnvConfig.MAX_SUBTASKS_PER_TASK, 1))
    task_p = np.zeros((EnvConfig.MAX_SUBTASKS_PER_TASK, 3))
    java_task_p = state_data.get('taskP', task_p)
    for r_idx, row in enumerate(java_task_p):
        if r_idx < EnvConfig.MAX_SUBTASKS_PER_TASK:
            for c_idx, val in enumerate(row):
                if c_idx < 3:
                    task_p[r_idx][c_idx] = val
    task_size = task_p[:,0:1]
    task_tra_size = task_p[:,1:]
    r = EnvConfig.MAX_TRASIZE - EnvConfig.MIN_TRASIZE
    task_tra_size = np.where(
        r ==0,
        0,
        (task_tra_size-EnvConfig.MIN_TRASIZE) / r
    )

    r=EnvConfig.MAX_TASKSIZE-EnvConfig.MIN_TASKSIZE
    task_size = np.where(
        r == 0,
        0,
        (task_size - EnvConfig.MIN_TASKSIZE) / r
    )
    task_tra_size = task_tra_size.flatten()
    task_size = task_size.flatten()

    # 4. 边缘服务器处理能力
    server_capacities = np.array(state_data.get('mips', [0.0] * EnvConfig.NUM_SERVERS))
    r = EnvConfig.MAX_DEVICEMIP - EnvConfig.MIN_DEVICEMIP
    server_capacities = np.where(
        r == 0,
        0,
        (server_capacities - EnvConfig.MIN_DEVICEMIP) / r
    )

    # 5. 边缘服务器的可用时间
    server_queue_lengths = np.array(state_data.get('avTimes', [0] * EnvConfig.NUM_SERVERS))
    r = EnvConfig.MAX_AVTIMRANGE - EnvConfig.MIN_AVTIMRANGE
    server_queue_lengths = np.where(
        r == 0,
        0,
        (server_queue_lengths - EnvConfig.MIN_AVTIMRANGE) / r
    )
    # 6. 边缘服务器之间的通信速率矩阵 (填充到 NUM_SERVERS x NUM_SERVERS)
    # Java端可能直接提供这个矩阵，但如果子任务调度不涉及跨服务器的数据依赖传输时间，
    # 那么这个信息可能更多是用于环境感知而非直接用于行动决策的时间计算。
    # 这里我们将其展平加入状态，以满足要求。
    network_comm_rates = np.array(state_data.get('netWork', [[0.0] * EnvConfig.NUM_SERVERS for _ in range(EnvConfig.NUM_SERVERS)])).flatten()
    r = EnvConfig.MAX_NETWORK - EnvConfig.MIN_NETWORK
    network_comm_rates = np.where(
        r == 0,
        0,
        (network_comm_rates - EnvConfig.MIN_NETWORK) / r
    )

    # 拼接所有特征
    state_vector = np.concatenate([
        diff,
        task_size,
        task_tra_size,
        dependency_matrix,
        server_capacities,
        server_queue_lengths,
        network_comm_rates,
    ]).astype(np.float32)

    # 动态计算 STATE_DIM，并更新 PPOConfig
    if EnvConfig.STATE_DIM != len(state_vector):
        print(f"WARNING: PPOConfig.STATE_DIM ({EnvConfig.STATE_DIM}) does not match actual state vector length ({len(state_vector)}). Updating PPOConfig.STATE_DIM.")
        EnvConfig.STATE_DIM = len(state_vector)

    return torch.from_numpy(state_vector).float().unsqueeze(0) # Unsqueeze for batch dimension

