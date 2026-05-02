"""
将训练好的 PPO 模型导出为 TorchScript 格式（比 ONNX 更可靠）
"""
import torch
import numpy as np
from stable_baselines3 import PPO
import gymnasium as gym
import gymnasium_robotics

MODEL_PATH = "./checkpoints/ppo_final_model.zip"
OUTPUT_TS_PATH = "./checkpoints/policy_actor.pt"

def export_to_torchscript():
    # 加载模型
    print(f"Loading model from {MODEL_PATH}...")
    model = PPO.load(MODEL_PATH)

    # 创建环境获取观测空间信息
    env = gym.make('FetchPickAndPlace-v4')
    obs, _ = env.reset()

    # 获取观测维度
    obs_dim = obs['observation'].shape[0]  # 25
    goal_dim = obs['achieved_goal'].shape[0]  # 3
    action_dim = model.action_space.shape[0]  # 4

    print(f"Observation dim: {obs_dim}")
    print(f"Goal dim: {goal_dim}")
    print(f"Action dim: {action_dim}")

    # 获取 policy
    policy = model.policy
    policy.eval()

    # 创建示例输入
    dummy_obs = torch.randn(1, obs_dim)
    dummy_achieved_goal = torch.randn(1, goal_dim)
    dummy_desired_goal = torch.randn(1, goal_dim)

    # 定义 Actor Module
    class ActorModule(torch.nn.Module):
        def __init__(self, policy):
            super().__init__()
            self.policy = policy

        def forward(self, observation, achieved_goal, desired_goal):
            obs_dict = {
                'observation': observation,
                'achieved_goal': achieved_goal,
                'desired_goal': desired_goal,
            }
            action, _, _ = self.policy.forward(obs_dict, deterministic=True)
            return action

    actor_module = ActorModule(policy)
    actor_module.eval()

    # 测试
    print("\nTesting actor module...")
    with torch.no_grad():
        test_action = actor_module(dummy_obs, dummy_achieved_goal, dummy_desired_goal)
        print(f"Test action shape: {test_action.shape}")
        print(f"Test action: {test_action}")

    # 使用 torch.jit.trace 导出 TorchScript
    print(f"\nExporting to TorchScript: {OUTPUT_TS_PATH}...")

    with torch.no_grad():
        traced_actor = torch.jit.trace(
            actor_module,
            (dummy_obs, dummy_achieved_goal, dummy_desired_goal)
        )

    # 保存 TorchScript 模型
    traced_actor.save(OUTPUT_TS_PATH)
    print(f"✅ TorchScript model saved to {OUTPUT_TS_PATH}")

    # 验证加载
    print("\nVerifying TorchScript model...")
    loaded_actor = torch.jit.load(OUTPUT_TS_PATH)

    with torch.no_grad():
        loaded_action = loaded_actor(dummy_obs, dummy_achieved_goal, dummy_desired_goal)

    diff = torch.abs(test_action - loaded_action).max().item()
    print(f"Max difference: {diff}")

    if diff < 1e-6:
        print("✅ TorchScript model works correctly!")
    else:
        print(f"⚠️  Outputs differ (max diff: {diff})")

    # 打印使用说明
    print("\n" + "="*60)
    print("Export completed successfully!")
    print("="*60)
    print(f"\nTorchScript model: {OUTPUT_TS_PATH}")
    print("\n使用方法:")
    print("""
import torch

# 加载模型
actor = torch.jit.load("checkpoints/policy_actor.pt")

# 推理
observation = torch.randn(1, 25)      # 机器人状态
achieved_goal = torch.randn(1, 3)     # 当前物体位置
desired_goal = torch.randn(1, 3)      # 目标位置

action = actor(observation, achieved_goal, desired_goal)
print(f"Action: {action}")
""")
    print("="*60)

    env.close()

if __name__ == "__main__":
    export_to_torchscript()
