import gymnasium as gym
import numpy as np
import random
import matplotlib

# -----------------------------
# 选择后端
# -----------------------------
# 如果在无 GUI 环境（比如 Conda + Windows），用 Agg 保存图片即可
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Q-Learning智能体
class QLearning:
    def __init__(self,state_dim,action_dim,learning_rate = 0.1,gamma = 0.99,epsilon=0.1):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.lr = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.Q = np.zeros((state_dim,action_dim))

    def choose_action(self,state):
        # ε-greedy 策略
        if random.random()<self.epsilon:
            return random.randint(0,self.action_dim-1)
        else:
            return np.argmax(self.Q[state])

    def update(self,state,action,reward,next_state,done):
        # Q-learning 更新公式（异策略 TD）
        target = reward
        if not done:
            target +=self.gamma*np.max(self.Q[next_state])
        self.Q[state,action] += self.lr*(target-self.Q[state,action])

# 初始化环境

env = gym.make("CliffWalking-v0")
agent = QLearning(
    state_dim=env.observation_space.n,
    action_dim=env.action_space.n,
    learning_rate=0.1,
    gamma=0.99,
    epsilon=0.1
)

rewards = []
ma_rewards = []
train_eps = 500
for i in range(train_eps):
    ep_reward = 0
    state,_ = env.reset()
    done = False
    while not done:
        action = agent.choose_action(state)
        next_state,reward,terminated,truncated,_ = env.step(action)
        done = terminated or truncated

        agent.update(state,action,reward,next_state,done)
        state = next_state
        ep_reward+=reward
    rewards.append(ep_reward)
    # 平滑
    if ma_rewards:
        ma_rewards.append(ma_rewards[-1] * 0.9 + ep_reward * 0.1)
    else:
        ma_rewards.append(ep_reward)

    if (i + 1) % 50 == 0:
        print(f"Episode:{i + 1}/{train_eps}, reward:{ep_reward:.1f}")

plt.figure(figsize=(12,6))
plt.plot(rewards, label='Episode Reward')
plt.plot(ma_rewards, label='Moving Average Reward', color='red')
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.title('Q-learning on CliffWalking-v0')
plt.legend()
plt.tight_layout()
plt.savefig("q_learning_reward.png")  # 保存图片
print("Reward curve saved to q_learning_reward.png")
for ep in range(3):  # 可视化 3 个回合
    state, _ = env.reset()
    done = False
    ep_reward = 0
    print(f"\n[Test Episode {ep+1}]")

    while not done:
        # 测试时使用纯贪心策略（不探索）
        action = np.argmax(agent.Q[state])
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        ep_reward += reward
        state = next_state

    print(f"Test Episode Reward: {ep_reward}")

env.close()