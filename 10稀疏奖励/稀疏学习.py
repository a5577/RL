import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ======================
# 1. Actor 网络
# ======================
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, x):
        return torch.softmax(self.net(x), dim=-1)


# ======================
# 2. 特征提取器 φ
# ======================
class FeatureEncoder(nn.Module):
    def __init__(self, state_dim, feature_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, feature_dim),
            nn.ReLU()
        )

    def forward(self, x):
        return self.net(x)


# ======================
# 3. ICM 模块
# ======================
class ICM(nn.Module):
    def __init__(self, state_dim, action_dim, feature_dim=64):
        super().__init__()

        self.encoder = FeatureEncoder(state_dim, feature_dim)

        # 反向模型 (Inverse Model)
        self.inverse = nn.Sequential(
            nn.Linear(feature_dim * 2, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

        # 前向模型 (Forward Model)
        self.forward_model = nn.Sequential(
            nn.Linear(feature_dim + action_dim, 128),
            nn.ReLU(),
            nn.Linear(128, feature_dim)
        )

    def forward(self, state, next_state, action_onehot):
        phi_s = self.encoder(state)
        phi_next = self.encoder(next_state)

        # 反向预测动作
        inv_input = torch.cat([phi_s, phi_next], dim=1)
        pred_action = self.inverse(inv_input)

        # 前向预测特征
        fwd_input = torch.cat([phi_s, action_onehot], dim=1)
        pred_phi_next = self.forward_model(fwd_input)

        return pred_action, pred_phi_next, phi_next


# ======================
# 4. 训练
# ======================
env = gym.make("MountainCar-v0")
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

actor = Actor(state_dim, action_dim).to(device)
icm = ICM(state_dim, action_dim).to(device)

optimizer = optim.Adam(list(actor.parameters()) + list(icm.parameters()), lr=1e-3)

gamma = 0.99
beta = 0.2      # 内在奖励权重
lambda_icm = 0.2

episodes = 300

for episode in range(episodes):
    state, _ = env.reset()
    done = False

    log_probs = []
    rewards = []
    states = []
    actions = []
    next_states = []

    total_reward = 0

    while not done:
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)

        probs = actor(state_tensor)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()

        next_state, ext_reward, terminated, truncated, _ = env.step(action.item())
        done = terminated or truncated

        log_probs.append(dist.log_prob(action))
        rewards.append(ext_reward)
        states.append(state)
        actions.append(action.item())
        next_states.append(next_state)

        state = next_state
        total_reward += ext_reward

    # 转为Tensor
    states = torch.FloatTensor(states).to(device)
    next_states = torch.FloatTensor(next_states).to(device)
    actions_tensor = torch.LongTensor(actions).to(device)
    action_onehot = torch.zeros(len(actions), action_dim).to(device)
    action_onehot.scatter_(1, actions_tensor.unsqueeze(1), 1)

    # ICM 前向
    pred_action, pred_phi_next, phi_next = icm(states, next_states, action_onehot)

    # 计算 ICM loss
    inverse_loss = nn.CrossEntropyLoss()(pred_action, actions_tensor)
    forward_loss = 0.5 * ((pred_phi_next - phi_next.detach())**2).sum(dim=1).mean()

    icm_loss = (1 - lambda_icm) * inverse_loss + lambda_icm * forward_loss

    # 内在奖励
    intrinsic_reward = 0.5 * ((pred_phi_next - phi_next.detach())**2).sum(dim=1)
    intrinsic_reward = intrinsic_reward.detach().cpu().numpy()

    # 总奖励
    total_rewards = np.array(rewards) + beta * intrinsic_reward

    # 计算折扣回报
    returns = []
    G = 0
    for r in reversed(total_rewards):
        G = r + gamma * G
        returns.insert(0, G)
    returns = torch.FloatTensor(returns).to(device)
    returns = (returns - returns.mean()) / (returns.std() + 1e-8)

    # Policy Loss
    policy_loss = []
    for log_prob, G in zip(log_probs, returns):
        policy_loss.append(-log_prob * G)
    policy_loss = torch.stack(policy_loss).sum()

    loss = policy_loss + icm_loss

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if episode % 10 == 0:
        print(f"Episode {episode}, Extrinsic Reward: {total_reward:.2f}")

env.close()
