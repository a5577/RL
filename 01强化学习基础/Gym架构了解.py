import gymnasium as gym

# 创建一个环境
env = gym.make("Taxi-v3")
# 充值环境开启一个新的回合
observation = env.reset()
# 加载模型/智能体
"""
可能是：
训练好的 Q-learning 表
神经网络策略（DQN / PPO）
或者一个简单函数（比如随机策略）
"""
agent = load_agent()
for step in range(100):
    # 智能体根据当前状态做决策
    action = agent(observation)
    observation,reward,done,info = env.step(action)