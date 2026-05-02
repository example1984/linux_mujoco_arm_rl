"""
PPO Training Script for MuJoCo Robotic Arm
使用 FetchPickAndPlace 环境进行机械臂抓取训练

使用方式:
    python train.py              # 无头模式（默认，训练快）
    python train.py --render     # 有头模式（实时可视化，训练慢）
"""

import os
import sys
import subprocess
import atexit
import signal
import datetime
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
import wandb
from tqdm import tqdm
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import gymnasium as gym
import gymnasium_robotics  # 注册 Fetch 环境

# 命令行参数
parser = argparse.ArgumentParser(description='PPO Training for Fetch Robot')
parser.add_argument('--render', action='store_true', help='开启实时可视化（有头模式）')
parser.add_argument('--render-freq', type=int, default=1, help='渲染频率（每N步渲染一次）')
args = parser.parse_args()

# Configuration
TOTAL_TIMESTEPS = 50_000
CHECKPOINT_FREQ = 10_000
CHECKPOINT_DIR = "./checkpoints"
LOG_DIR = "./logs"

# 选择环境（从简单到难）
# ENV_NAME = "FetchReach-v4"        # 最简单：到达目标
# ENV_NAME = "FetchPush-v4"         # 中等：推动物体
ENV_NAME = "FetchPickAndPlace-v4"   # 较难：抓取放置
# ENV_NAME = "FetchSlide-v4"        # 较难：滑动

# 统一的实验名称
RUN_NAME = f"ppo_fetch_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"

# W&B Configuration
WANDB_PROJECT = "fetch-arm-rl"
WANDB_ENTITY = None


class WandbCallback(BaseCallback):
    """Custom callback to log training metrics to W&B."""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.episode_rewards.append(info["episode"]["r"])
                self.episode_lengths.append(info["episode"]["l"])
                metrics = {
                    "episode_reward": info["episode"]["r"],
                    "episode_length": info["episode"]["l"],
                    "timesteps": self.num_timesteps,
                }
                wandb.log(metrics)

        return True

    def _on_rollout_end(self) -> None:
        """每 rollout 记录一次"""
        wandb.log({"timesteps": self.num_timesteps})


class ProgressBarCallback(BaseCallback):
    """自定义进度条回调"""

    def __init__(self, total_timesteps: int, verbose=0):
        super().__init__(verbose)
        self.total_timesteps = total_timesteps
        self.pbar = None

    def _on_training_start(self) -> None:
        self.pbar = tqdm(
            total=self.total_timesteps,
            desc="Training",
            unit="steps",
            ncols=100,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"
        )

    def _on_step(self) -> bool:
        if self.pbar:
            self.pbar.update(1)
        return True

    def _on_training_end(self) -> None:
        if self.pbar:
            self.pbar.close()


class RenderCallback(BaseCallback):
    """实时渲染回调，在训练过程中显示 MuJoCo Viewer"""

    def __init__(self, render_freq: int = 1, verbose=0):
        super().__init__(verbose)
        self.render_freq = render_freq

    def _on_step(self) -> bool:
        if self.n_calls % self.render_freq == 0:
            try:
                self.model.env.render()
            except Exception as e:
                pass  # 忽略渲染错误
        return True


class TensorBoardExtendedCallback(BaseCallback):
    """
    扩展 TensorBoard 记录。

    记录时机：每 rollout（即每 n_steps=2048 步）
    - Action 分维度 scalar（mean, std）
    - Action 分维度 histogram
    - 网络权重 histogram
    - 环境渲染图像（每 5 个 rollout）
    """

    def __init__(
        self,
        env,
        render_every_n_rollout: int = 5,
        verbose=0
    ):
        super().__init__(verbose)
        self.env = env
        self.render_every_n_rollout = render_every_n_rollout
        self.writer = None
        self.rollout_count = 0
        self.action_names = ['x', 'y', 'z', 'gripper']

    def _on_training_start(self) -> None:
        log_dir = self.model.logger.dir if hasattr(self.model.logger, 'dir') else None
        if log_dir is None:
            print("Warning: Could not get log directory from SB3 logger")
            return
        self.writer = SummaryWriter(log_dir=log_dir)
        print(f"TensorBoard extended logging started at {log_dir}")

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        """在 rollout 结束时记录数据（每 n_steps 步触发一次）"""
        if self.writer is None:
            return

        self.rollout_count += 1

        # 获取 rollout buffer 中的 actions
        buffer = self.model.rollout_buffer
        actions = buffer.actions  # shape: (buffer_size, n_envs, action_dim)

        # 展平: (2048, 1, 4) -> (2048, 4)
        if actions.ndim == 3:
            actions = actions.squeeze(1)

        # 1. 记录 Action 分维度 Scalar（mean, std）
        for i, name in enumerate(self.action_names):
            action_dim = actions[:, i]
            self.writer.add_scalar(f"action/{name}_mean", action_dim.mean(), self.num_timesteps)
            self.writer.add_scalar(f"action/{name}_std", action_dim.std(), self.num_timesteps)

        # 2. 记录 Action 分维度 Histogram
        for i, name in enumerate(self.action_names):
            action_dim = actions[:, i]
            self.writer.add_histogram(f"action_dist/{name}", action_dim, self.num_timesteps)

        # 3. 记录网络权重 Histogram
        try:
            for name, param in self.model.policy.named_parameters():
                if param.requires_grad:
                    self.writer.add_histogram(
                        f"network_weights/{name}",
                        param.data.cpu().numpy(),
                        self.num_timesteps
                    )
        except Exception as e:
            print(f"Warning: Could not log network weights: {e}")

        # 4. 每 N 个 rollout 记录环境渲染图像
        if self.rollout_count % self.render_every_n_rollout == 0:
            self._log_render_image()

    def _log_render_image(self) -> None:
        if self.writer is None:
            return
        try:
            render_result = None
            if hasattr(self.env, 'render'):
                render_result = self.env.render()
            if render_result is None and hasattr(self.model, 'env'):
                try:
                    render_result = self.model.env.render()
                except:
                    pass
            if render_result is None and hasattr(self.model.env, 'envs'):
                try:
                    render_result = self.model.env.envs[0].render()
                except:
                    pass

            if render_result is not None:
                if isinstance(render_result, np.ndarray):
                    if render_result.ndim == 3:
                        img = np.transpose(render_result, (2, 0, 1))
                        if img.dtype == np.uint8:
                            img = img.astype(np.float32) / 255.0
                        self.writer.add_image("image/env_render", img, self.num_timesteps)
        except Exception as e:
            print(f"Warning: Could not render environment: {e}")

    def _on_training_end(self) -> None:
        if self.writer:
            self.writer.close()


def main():
    wandb.init(
        project=WANDB_PROJECT,
        entity=WANDB_ENTITY,
        name=RUN_NAME,
        config={
            "total_timesteps": TOTAL_TIMESTEPS,
            "env": ENV_NAME,
            "learning_rate": 3e-4,
        },
        sync_tensorboard=True,
    )

    # 启动 TensorBoard
    tensorboard_process = None
    try:
        tensorboard_process = subprocess.Popen(
            ["tensorboard", "--logdir", LOG_DIR, "--port", "6006", "--host", "0.0.0.0"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        print(f"✅ TensorBoard started at http://localhost:6006")
        print(f"✅ W&B dashboard: {wandb.run.url}")
    except Exception as e:
        print(f"Warning: Could not start TensorBoard: {e}")

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    # 创建环境（根据参数选择渲染模式）
    if args.render:
        render_mode = 'human'  # 有头模式：实时窗口
        print("🖥️  有头模式：将显示实时可视化窗口")
    else:
        render_mode = 'rgb_array'  # 无头模式：只记录图像
        print("🚀 无头模式：训练速度更快")

    env = gym.make(ENV_NAME, render_mode=render_mode)
    print(f"Environment: {ENV_NAME}")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")

    # Setup callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=CHECKPOINT_FREQ,
        save_path=CHECKPOINT_DIR,
        name_prefix="ppo_checkpoint",
    )
    wandb_callback = WandbCallback()
    tb_extended_callback = TensorBoardExtendedCallback(
        env=env,
        render_every_n_rollout=5,  # 每 5 个 rollout 记录一次图像
    )
    progress_callback = ProgressBarCallback(total_timesteps=TOTAL_TIMESTEPS)

    # 有头模式时添加渲染回调
    render_callback = RenderCallback(render_freq=args.render_freq) if args.render else None

    # Initialize PPO model
    model = PPO(
        "MultiInputPolicy",  # Fetch 环境使用 dict observation
        env,
        verbose=1,
        tensorboard_log=LOG_DIR,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
    )

    print(f"\nStarting PPO training for {TOTAL_TIMESTEPS:,} timesteps...")
    print(f"Checkpoints will be saved every {CHECKPOINT_FREQ:,} steps to {CHECKPOINT_DIR}")
    print("Press Ctrl+C to stop training early")

    # 构建回调列表
    callbacks = [checkpoint_callback, wandb_callback, tb_extended_callback, progress_callback]
    if render_callback:
        callbacks.append(render_callback)

    try:
        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            callback=callbacks,
            progress_bar=False,
            tb_log_name=RUN_NAME,
        )

        final_model_path = os.path.join(CHECKPOINT_DIR, "ppo_final_model")
        model.save(final_model_path)
        print(f"\nTraining complete! Final model saved to {final_model_path}")
        wandb.save(final_model_path + ".zip")

    except KeyboardInterrupt:
        print("\nTraining interrupted by user!")
        interrupt_path = os.path.join(CHECKPOINT_DIR, "ppo_interrupted")
        model.save(interrupt_path)
        print(f"Model saved to {interrupt_path}.zip")

    finally:
        if tensorboard_process is not None:
            tensorboard_process.terminate()
            print("TensorBoard stopped")
        wandb.finish()
        env.close()


if __name__ == "__main__":
    main()
