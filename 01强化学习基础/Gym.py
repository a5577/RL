import gymnasium as gym

# 声明渲染模式（人类可视化窗口）human表示用窗口实时显示动画
env = gym.make("CartPole-v1", render_mode="human")
"""
obs:环境状态
info:额外调试信息
"""
obs, info = env.reset()

for step in range(1000):
    # 从动作空间中随机选一个动作
    action = env.action_space.sample()  # 随机动作（demo 用）
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

    if done:
        obs, info = env.reset()   # 重新开始新一回合
    print(obs)
env.close()
