import gymnasium as gym
import numpy as np
env = gym.make('MountainCar-v0',render_mode='human')
print('观测空间 = {}'.format(env.observation_space))
print('动作空间 = {}'.format(env.action_space))
print('观测范围 = {} ~ {}'.format(env.observation_space.low,
        env.observation_space.high))
print('动作数 = {}'.format(env.action_space.n))

# 实现智能体控制小车移动
class SimpleAgent:
    def __init__(self,env):
        pass

    def decide(self,observation):# 决策
        # 位置和速度
        position,velocity = observation
        # 下界和上界
        lb = min(-0.09 * (position + 0.25) ** 2 + 0.03,
                0.3 * (position + 0.9) ** 4 - 0.008)
        ub = -0.07 * (position + 0.38) ** 2 + 0.07
        if lb<velocity<ub:
            action = 2
        else:
            action = 1
        return action

    def learn(self,*args):
        pass

agent = SimpleAgent(env)
# 智能体与环境交互

def play(env,agent,render=False,train=False):
    # 记录回合总奖励，初始值为0
    episode_reward = 0
    # 环境重置
    observation,info= env.reset(seed=42)
    while True:
        if render:
            # 图像显示
            env.render()
        action = agent.decide(observation)
        next_observation, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        episode_reward+=reward
        # 架构学习中，没有learn函数，智能体不能学习
        if train:
            agent.learn(observation,action,reward,done)
        if done:
            break
        observation = next_observation
    return episode_reward
if __name__ == '__main__':
    episode_rewards = [play(env, agent) for _ in range(100)]
    print('平均回合奖励 = {}'.format(np.mean(episode_rewards)))
    env.close()