"""
多环境并行训练示例
使用 SubprocVecEnv 创建多个并行环境
"""
import gymnasium as gym
import gymnasium_robotics
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.env_util import make_vec_env
import os

# 配置
ENV_NAME = "FetchPickAndPlace-v4"
NUM_ENVS = 4  # 并行环境数量
TOTAL_TIMESTEPS = 50_000
LOG_DIR = "./logs"

os.makedirs(LOG_DIR, exist_ok=True)

print(f"=== 多环境并行训练 ===")
print(f"环境数量: {NUM_ENVS}")
print(f"环境名称: {ENV_NAME}")

# 方法一：使用 make_vec_env（简单）
# vec_env = make_vec_env(ENV_NAME, n_envs=NUM_ENVS, render_mode='rgb_array')

# 方法二：使用 SubprocVecEnv（真正并行，推荐用于复杂环境）
def make_env():
    def _init():
        env = gym.make(ENV_NAME, render_mode='rgb_array')
        return env
    return _init

vec_env = SubprocVecEnv([make_env() for _ in range(NUM_ENVS)])

print(f"\n观测空间: {vec_env.observation_space}")
print(f"动作空间: {vec_env.action_space}")

# 创建 PPO 模型
model = PPO(
    "MultiInputPolicy",
    vec_env,
    verbose=1,
    tensorboard_log=LOG_DIR,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
)

print(f"\n开始训练 {TOTAL_TIMESTEPS:,} 步...")
model.learn(total_timesteps=TOTAL_TIMESTEPS)

# 保存模型
model.save("./checkpoints/ppo_parallel_model")
print("\n✅ 训练完成，模型已保存")

vec_env.close()
