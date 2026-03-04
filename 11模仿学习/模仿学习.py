import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# 创建环境
env = gym.make("CartPole-v1")
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

# ==========================
# 2. 构造“专家策略”
# ==========================
# 这里用一个简单规则当专家：
# 如果杆子角度 > 0 就向右，否则向左
# state = [小车位置, 小车速度, 杆子角度, 杆子角速度]

def expert_policy(state):
    angle = state[2]
    return 1 if angle > 0 else 0

# ==========================
# 3. 采集专家数据
# ==========================

def collect_expert_data(episodes=100):
    states = []
    actions = []

    for _ in range(episodes):
        state,_ = env.reset()
        done = False
        while not done:
            action = expert_policy(state)
            states.append(state)
            actions.append(action)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            state = next_state
    return np.array(states),np.array(actions)
print("正在采集专家数据...")
states, actions = collect_expert_data()
print("数据采集完成:", states.shape)

# ==========================
# 4. 定义行为克隆网络
# ==========================
class PolicyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, x):
        return self.net(x)

policy = PolicyNet()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(policy.parameters(), lr=1e-3)

# ==========================
# 5. 训练行为克隆模型
# ==========================
states_tensor = torch.FloatTensor(states)
actions_tensor = torch.LongTensor(actions)

print("开始训练 Behavior Cloning...")

for epoch in range(20):
    logits = policy(states_tensor)
    loss = criterion(logits,actions_tensor)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")

print("训练完成！")

# ==========================
# 6. 测试克隆策略
# ==========================
def evaluate_policy(episodes=10):
    total_reward = 0

    for _ in range(episodes):
        state, _ = env.reset()
        done = False
        episode_reward = 0

        while not done:
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            with torch.no_grad():
                logits = policy(state_tensor)
                action = torch.argmax(logits).item()

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            state = next_state
            episode_reward += reward

        total_reward += episode_reward

    return total_reward / episodes

avg_reward = evaluate_policy()
print("克隆策略平均奖励:", avg_reward)

env.close()
