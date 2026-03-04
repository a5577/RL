import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli
from torch.autograd import Variable
import numpy as np
import gymnasium as gym

cfg = {
    "env_name": "CartPole-v1",
    "gamma": 0.99,
    "lr": 0.001,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "episodes": 500
}

device = torch.device(cfg["device"])
print(device)
class PGNet(nn.Module):
    def __init__(self,input_dim,out_dim,hidden_dim=128):
        super().__init__()
        self.fc1 = nn.Linear(input_dim,hidden_dim)
        self.fc2 = nn.Linear(hidden_dim,hidden_dim)
        self.fc3 = nn.Linear(hidden_dim,out_dim)

    def forward(self,x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = torch.sigmoid(self.fc3(x))
        return x

# ==============================
# REINFORCE算法
# ==============================
class PolicyGradient:
    def __init__(self,model,memory,cfg):
        self.gamma = cfg['gamma']
        self.device = torch.device(cfg['device'])
        self.memory = memory
        self.policy_net = model.to(self.device)
        self.optimizer = torch.optim.RMSprop(self.policy_net.parameters(), lr=cfg['lr'])

    def sample_action(self,state):
        state = torch.from_numpy(state).float().to(self.device)
        state = Variable(state)
        probs = self.policy_net(state)
        m = Bernoulli(probs)
        action = m.sample()
        action = action.detach().cpu().numpy().astype(int)[0]
        return action

    def predict_action(self,state):

        state = torch.from_numpy(state).float().to(self.device)
        state = Variable(state)
        probs = self.policy_net(state)
        m = Bernoulli(probs) # 伯努利分布
        action = m.sample()
        action = action.detach().cpu().numpy().astype(int)[0]
        return action

    def update(self):
        # 从 memory 取出轨迹
        state_pool,action_pool,reward_pool = self.memory.sample()
        state_pool, action_pool, reward_pool = list(state_pool), list(action_pool), list(reward_pool)
        running_add = 0
        for i in reversed(range(len(reward_pool))):
            if reward_pool[i] == 0:
                running_add = 0
            else:
                running_add = running_add*self.gamma+reward_pool[i]
                reward_pool[i] = running_add
        # 归一化
        reward_mean = np.mean(reward_pool)
        reward_std = np.std(reward_pool)
        for i in range(len(reward_pool)):
            reward_pool[i] = (reward_pool[i]-reward_mean)/reward_std

        # 梯度清零
        self.optimizer.zero_grad()
        for j in range(len(reward_pool)):
            state = state_pool[j]
            action = torch.FloatTensor([action_pool[j]]).to(self.device)
            reward = reward_pool[j]
            state = Variable(torch.from_numpy(state).float()).to(self.device)
            probs = self.policy_net(state)
            m = Bernoulli(probs)
            loss = -m.log_prob(action)*reward
            loss.backward()
        self.optimizer.step()
        self.memory.clear()

# ==============================
# 简单 Memory 类
# ==============================

class Memory:
    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []

    def push(self, state, action, reward):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)

    def sample(self):
        return self.states, self.actions, self.rewards

    def clear(self):
        self.states = []
        self.actions = []
        self.rewards = []

def main():
    env = gym.make(cfg["env_name"])
    state_dim = env.observation_space.shape[0]
    action_dim = 1
    memory = Memory()
    model = PGNet(state_dim,action_dim)
    agent = PolicyGradient(model,memory,cfg)
    for episode in range(cfg["episodes"]):
        state,_ =env.reset()
        total_reward = 0
        while True:
            action = agent.sample_action(state)
            next_state,reward,done,truncated,_ = env.step(action)
            memory.push(state,action,reward)
            state = next_state
            total_reward+=reward
            if done or truncated:
                break
        agent.update()
        print(f"Episode: {episode}, Reward: {total_reward}")
    env.close()

if __name__ == '__main__':
    main()