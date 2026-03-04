import torch.nn as nn
import torch.nn.functional as F
import random
from collections import deque
import torch
from torch.distributions import Categorical
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import copy
import gymnasium as gym
import os


# ================= Actor =================
class ActorSoftmax(nn.Module):
    def __init__(self,input_dim,output_dim,hidden_dim=256):
        super().__init__()
        self.fc1 = nn.Linear(input_dim,hidden_dim)
        self.fc2 = nn.Linear(hidden_dim,hidden_dim)
        self.fc3 = nn.Linear(hidden_dim,output_dim)

    def forward(self,x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        probs = F.softmax(self.fc3(x),dim=1)
        return probs


# ================= Critic =================
class Critic(nn.Module):
    def __init__(self,input_dim,output_dim,hidden_dim=256):
        super().__init__()
        assert output_dim==1
        self.fc1 = nn.Linear(input_dim,hidden_dim)
        self.fc2 = nn.Linear(hidden_dim,hidden_dim)
        self.fc3 = nn.Linear(hidden_dim,output_dim)

    def forward(self,x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        value = self.fc3(x)
        return value


# ================= Replay =================
class ReplayBufferQue:
    def __init__(self,capacity:int):
        self.capacity = capacity
        self.buffer = deque(maxlen=self.capacity)

    def push(self,transitions):
        self.buffer.append(transitions)

    def sample(self,batch_size:int,sequential:bool=False):
        if batch_size>len(self.buffer):
            batch_size = len(self.buffer)
        if sequential:
            rand = random.randint(0,len(self.buffer)-batch_size)
            batch =[self.buffer[i] for i in range(rand,rand+batch_size)]
            return zip(*batch)
        else :
            batch = random.sample(self.buffer,batch_size)
            return zip(*batch)

    def clear(self):
        self.buffer.clear()

    def __len__(self):
        return len(self.buffer)


class PGReplay(ReplayBufferQue):
    def __init__(self):
        self.buffer = deque()

    def sample(self):
        batch = list(self.buffer)
        return zip(*batch)


# ================= Config =================
class Config:
    def __init__(self) -> None:
        self.env_name = "CartPole-v1"
        self.seed = 1
        self.device = "cuda"
        self.train_eps = 200
        self.test_eps = 20
        self.max_steps = 200
        self.eval_eps = 5
        self.eval_per_episode = 10

        self.gamma = 0.99
        self.k_epochs = 4
        self.actor_lr = 0.0003
        self.critic_lr = 0.0003
        self.eps_clip = 0.2
        self.entropy_coef = 0.01
        self.update_freq = 100
        self.actor_hidden_dim = 256
        self.critic_hidden_dim = 256


# ================= Agent =================
class Agent:
    def __init__(self,cfg)->None:
        self.gamma = cfg.gamma
        self.device = torch.device(cfg.device)
        self.actor = ActorSoftmax(cfg.n_states, cfg.n_actions, hidden_dim=cfg.actor_hidden_dim).to(self.device)
        self.critic = Critic(cfg.n_states, 1, hidden_dim=cfg.critic_hidden_dim).to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)
        self.memory = PGReplay()
        self.k_epochs = cfg.k_epochs
        self.eps_clip = cfg.eps_clip
        self.entropy_coef = cfg.entropy_coef
        self.sample_count = 0
        self.update_freq = cfg.update_freq

    def sample_action(self,state):
        self.sample_count += 1
        state = torch.tensor(state, device=self.device, dtype=torch.float32).unsqueeze(dim=0)
        probs = self.actor(state)
        dist = Categorical(probs)
        action = dist.sample()
        self.log_probs = dist.log_prob(action).detach()
        return action.detach().cpu().numpy().item()

    @torch.no_grad()
    def predict_action(self, state):
        state = torch.tensor(state, device=self.device, dtype=torch.float32).unsqueeze(dim=0)
        probs = self.actor(state)
        dist = Categorical(probs)
        action = dist.sample()
        return action.detach().cpu().numpy().item()

    def update(self):
        if self.sample_count % self.update_freq != 0 :
            return

        old_states,old_actions,old_log_probs,old_rewards,old_dones = self.memory.sample()
        old_states = torch.tensor(np.array(old_states), device=self.device, dtype=torch.float32)
        old_actions = torch.tensor(np.array(old_actions), device=self.device, dtype=torch.long)
        old_log_probs = torch.tensor(old_log_probs, device=self.device, dtype=torch.float32)

        returns = []
        discounted_sum = 0
        for reward,done in zip(reversed(old_rewards),reversed(old_dones)):
            if done:
                discounted_sum = 0
            discounted_sum = reward + (self.gamma * discounted_sum)
            returns.insert(0,discounted_sum)

        returns = torch.tensor(returns, device=self.device, dtype=torch.float32)
        returns = (returns - returns.mean()) / (returns.std() + 1e-5)

        for _ in range(self.k_epochs):
            values = self.critic(old_states)
            advantage = returns - values.detach()
            probs = self.actor(old_states)
            dist = Categorical(probs)
            new_probs = dist.log_prob(old_actions)
            ratio = torch.exp(new_probs - old_log_probs)

            surr1 = advantage * ratio
            surr2 = torch.clamp(ratio,1-self.eps_clip,1+self.eps_clip) * advantage

            actor_loss = -torch.min(surr1,surr2).mean() - self.entropy_coef * dist.entropy().mean()
            critic_loss = (returns - values).pow(2).mean()

            self.actor_optimizer.zero_grad()
            self.critic_optimizer.zero_grad()
            actor_loss.backward()
            critic_loss.backward()
            self.actor_optimizer.step()
            self.critic_optimizer.step()

        self.memory.clear()


# ================= 训练 =================
def train(cfg,env,agent):
    print("开始训练！")
    rewards = []
    best_ep_reward = 0
    output_agent = None

    for i_ep in range(cfg.train_eps):
        ep_reward = 0
        state, _ = env.reset()

        for _ in range(cfg.max_steps):
            action = agent.sample_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.memory.push((state, action,agent.log_probs,reward,done))
            state = next_state
            agent.update()
            ep_reward += reward

            if done:
                break

        if (i_ep + 1) % cfg.eval_per_episode == 0:
            sum_eval_reward = 0
            for _ in range(cfg.eval_eps):
                eval_ep_reward = 0
                state, _ = env.reset()
                for _ in range(cfg.max_steps):
                    action = agent.predict_action(state)
                    next_state, reward, terminated, truncated, _ = env.step(action)
                    done = terminated or truncated
                    state = next_state
                    eval_ep_reward += reward
                    if done:
                        break
                sum_eval_reward += eval_ep_reward

            mean_eval_reward = sum_eval_reward / cfg.eval_eps

            if mean_eval_reward >= best_ep_reward:
                best_ep_reward = mean_eval_reward
                output_agent = copy.deepcopy(agent)
                print(f"回合：{i_ep+1}/{cfg.train_eps}，奖励：{ep_reward:.2f}，评估奖励：{mean_eval_reward:.2f}，最佳评估奖励：{best_ep_reward:.2f}，更新模型！")
            else:
                print(f"回合：{i_ep+1}/{cfg.train_eps}，奖励：{ep_reward:.2f}，评估奖励：{mean_eval_reward:.2f}，最佳评估奖励：{best_ep_reward:.2f}")

        rewards.append(ep_reward)

    print("完成训练！")
    return output_agent, {'rewards': rewards}


# ================= 测试 =================
def test(cfg, env, agent):
    print("开始测试！")
    rewards = []
    for i_ep in range(cfg.test_eps):
        ep_reward = 0
        state, _ = env.reset()
        for _ in range(cfg.max_steps):
            action = agent.predict_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            state = next_state
            ep_reward += reward
            if done:
                break
        rewards.append(ep_reward)
        print(f"回合：{i_ep+1}/{cfg.test_eps}，奖励：{ep_reward:.2f}")

    print("完成测试")
    return {'rewards':rewards}


# ================= 其他 =================
def all_seed(env,seed):
    if seed == 0:
        return
    env.reset(seed=seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False


def env_agent_config(cfg):
    env = gym.make(cfg.env_name)
    all_seed(env,seed=cfg.seed)
    n_states = env.observation_space.shape[0]
    n_actions = env.action_space.n
    setattr(cfg, 'n_states', n_states)
    setattr(cfg, 'n_actions', n_actions)
    agent = Agent(cfg)
    return env,agent


if __name__ == '__main__':
    cfg = Config()
    env,agent = env_agent_config(cfg)
    best_agent, res_dic = train(cfg, env, agent)
    res_dic = test(cfg, env, best_agent)
