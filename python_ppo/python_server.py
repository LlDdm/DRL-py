import socket
import json
import time
import os

import numpy as np

from ppo_agent1 import PPO1Agent
from ppo_agent2 import PPO2Agent
from DQN_agent import DQNAgent, DDQNAgent
from GA_agent import GAAgent
from DDPG_agent import DDPGAgent
from ppo_config import PPOConfig
from env_config import EnvConfig

from utils import send_json_data, receive_json_data, process_state
def get_agent(agent_name):
    if agent_name == "PPO1":
        return PPO1Agent()
    elif agent_name == "PPO2":
        return PPO2Agent()
    elif agent_name == "DQN":
        return DQNAgent()
    elif agent_name == "DDQN":
        return DDQNAgent()
    elif agent_name == "DDPG":
        return DDPGAgent()
    elif agent_name == "GA":
        return GAAgent()
    else:
        raise ValueError(f"Unknown Agent: {agent_name}")

def main():
    # Optional: Load a pre-trained model
    # if os.path.exists("ppo_model.pth"):
    #     agent.load_model("ppo_model.pth")

    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # 防止端口占用
    server_socket.bind((EnvConfig.HOST, EnvConfig.PORT))
    server_socket.listen(1)
    print(f"Python server listening on {EnvConfig.HOST}:{EnvConfig.PORT}")

    conn = None
    try:
        conn, addr = server_socket.accept()
        print(f"Connected by Java client at {addr}")

        # Initial handshake (optional, but good practice)
        # Send initial config to Java if needed
        # send_json_data(conn, {"type": "config_ack", "message": "Ready to start simulation."})
        for agent_name in EnvConfig.AGENTs:
            print(f"\n================ STARTING TRAINING FOR {agent_name} ================")

            # 初始化当前算法 Agent
            agent = get_agent(agent_name)

            # # 可选: 加载已有模型
            # model_path = f"{agent_name.lower()}_model.pth"
            # if os.path.exists(model_path):
            #     # 注意：不同Agent的load_model实现可能略有不同，确保在基类中统一定义或处理异常
            #     try:
            #         agent.load_model(model_path)
            #     except Exception as e:
            #         print(f"Failed to load model for {agent_name}: {e}")

            # --- Main Training Loop ---
            for episode in range(0, EnvConfig.TOTAL_EPISODES):
                print(f"\n--- Episode {episode}/{EnvConfig.TOTAL_EPISODES} ---")

                # 6. java端初始化状态。
                # 请求Java端初始化状态
                send_json_data(conn, {"type": "init_episode"})
                init_response = receive_json_data(conn)
                if not init_response or init_response.get("type") != "episode_init_ack":
                    print("Error: Java client did not acknowledge episode initialization.")
                    break
                print("Java environment initialized for new episode.")

                # 9. java端将当前状态发送给python端。
                send_json_data(conn, {"type": "request_state"})
                state_response = receive_json_data(conn)
                if not state_response or state_response.get("type") != "state_update":
                    print(f"Error: Did not receive state_update from Java at timestep {t}.")
                    break

                current_state_data = state_response["state"]
                num_actual_subtasks = current_state_data.get("num_current_subtasks", 0)
                MAX_TIMESTEPS_PER_EPISODE = current_state_data.get("AppNum", 1000)
                print(f"Max timesteps per episode: {MAX_TIMESTEPS_PER_EPISODE}")

                observation = process_state(current_state_data)  # Stores the current state (S_t)

                for t in range(MAX_TIMESTEPS_PER_EPISODE):

                    # 10. python端的PPO根据java端发送来的状态，生成当前任务的action。
                    action, log_prob, value = agent.select_action(observation, num_actual_subtasks)

                    # 11. python端将action发送给Java端，Java端收到action后将当前任务调度到对应的服务器执行。
                    # 确保 action 转换为 list
                    if isinstance(action, np.ndarray):
                        action_list = action.tolist()
                    else:
                        action_list = action  # 假设已经是list

                    send_json_data(conn, {
                        "type": "action",
                        "action": action_list  # Convert numpy array to list for JSON
                    })

                    # 12. java端获取reward并进入下一个状态。
                    # 13. java端将此次获取的历史数据传给python端，python端将其保存到replaybuff中。
                    history_response = receive_json_data(conn)
                    if not history_response or history_response.get("type") != "history_data":
                        print(f"Error: Did not receive history_data from Java at timestep {t}.")
                        break

                    # Java sends the NEXT state (S_t+1) in the history_data after applying the action
                    next_observation_data = history_response["next_state"]
                    reward = history_response["reward"]
                    done = history_response["done"]

                    # Java sends the NEXT state (S_t+1) in the history_data after applying the action
                    num_actual_subtasks = next_observation_data.get("num_current_subtasks", 0)
                    next_observation = process_state(next_observation_data)

                    # --- 存储经验 (适配不同算法) ---
                    if agent_name in ["PPO1", "PPO2"]:
                        # PPO需要 log_prob 和 value
                        if not done and t != 0:
                            agent.add_to_buffer(observation, action, reward, done, log_prob, value)
                    elif agent_name in ["DQN", "DDQN", "DDPG"]:
                        # Off-policy 算法需要 S, A, R, S', Done
                        if not done:
                            # 注意：这里我们添加了一个通用接口 store_transition
                            # 如果是DDPG，store_transition内部会处理continuous action
                            if hasattr(agent, "store_transition"):
                                agent.store_transition(observation, action, reward, next_observation, done)
                    elif agent_name == "GA":
                        # GA 只记录Reward
                        agent.store_transition(None, None, reward, None, None)

                    # 更新状态
                    if not done:
                        observation = next_observation

                    # --- 触发更新 (Training Step) ---
                    # PPO: 在达到一定步数后更新
                    if agent_name in ["PPO1", "PPO2"]:
                        if agent.buffer.ptr >= PPOConfig.N_STEPS_PER_UPDATE:
                            agent.update_policy(next_observation, done)

                    # DQN/DDPG: 每步都尝试更新 (只要Buffer足够)
                    elif agent_name in ["DQN", "DDQN", "DDPG"]:
                        agent.update_policy(next_observation, done)

                    if done:
                        print(f"Episode finished at timestep {t}.")
                        break

                # End of episode, regardless of early termination or max timesteps
                agent.end_episode()
                print(f"[{agent_name}] Episode Reward: {agent.episodic_rewards[-1]:.2f}")

                # Logging & Saving
                if (episode + 1) % EnvConfig.LOG_INTERVAL == 0:
                    avg_reward = np.mean(agent.episodic_rewards[-EnvConfig.LOG_INTERVAL:])
                    print(f"[{agent_name}] Avg Reward (last {EnvConfig.LOG_INTERVAL}): {avg_reward:.2f}")

                if (episode + 1) % EnvConfig.SAVE_MODEL_INTERVAL == 0:
                    agent.save_model(f"{agent_name.lower()}_model_episode_{episode + 1}.pth")

    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if conn:
            conn.close()
        server_socket.close()
        print("Python server closed.")


if __name__ == '__main__':
    main()
