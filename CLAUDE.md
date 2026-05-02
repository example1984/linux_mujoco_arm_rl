# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

MuJoCo robotic arm reinforcement learning project using Stable-Baselines3 PPO with Gymnasium-Robotics Fetch environments. Designed for learning RL basics with state-based observations (no images).

## Commands

**Start training (headless, fast):**
```bash
python train.py
```

**Start training with real-time visualization (slower):**
```bash
python train.py --render
```

**Multi-environment parallel training (4 envs):**
```bash
python train_parallel.py
```

**MuJoCo viewer demo:**
```bash
python viewer_demo.py
```

**Load and use trained model:**
```python
from stable_baselines3 import PPO
import gymnasium as gym
import gymnasium_robotics

env = gym.make('FetchPickAndPlace-v4')
model = PPO.load("./checkpoints/ppo_final_model")
obs, _ = env.reset()
action, _ = model.predict(obs, deterministic=True)
```

## Architecture

### Training Pipeline
- `train.py` — Main training script with PPO algorithm, custom callbacks for logging
- `train_parallel.py` — Parallel training using SubprocVecEnv (4 environments)
- `viewer_demo.py` — MuJoCo passive viewer demo

### Callbacks (train.py)
- `WandbCallback` — Logs to W&B and SwanLab
- `ProgressBarCallback` — tqdm progress bar
- `RenderCallback` — Real-time rendering with `--render` flag
- `TensorBoardExtendedCallback` — Histograms, images, network weights

### MuJoCo Models (assets/fetch/)
MJCF XML format models copied from gymnasium_robotics:
- `robot.xml` — Fetch arm definition (7-DOF + gripper)
- `pick_and_place.xml`, `push.xml`, `reach.xml`, `slide.xml` — Task scenes
- `shared.xml` — Shared resources

### Observation Space (Dict)
Fetch environments use dict observations — requires `MultiInputPolicy`:
- `observation`: 25D vector (robot state + object state)
- `achieved_goal`: 3D (current object position)
- `desired_goal`: 3D (target position)

### Action Space
4D continuous: `[x, y, z, gripper]` — end-effector position delta + gripper open/close

## Available Environments

| Environment | Task | Difficulty |
|-------------|------|------------|
| `FetchReach-v4` | Reach target position | Easy |
| `FetchPush-v4` | Push object to target | Medium |
| `FetchPickAndPlace-v4` | Pick and place object | Hard |
| `FetchSlide-v4` | Slide object to target | Hard |

Change environment by editing `ENV_NAME` in `train.py`.

## Visualization Dashboards

All three platforms are auto-started:
- TensorBoard: http://localhost:6006
- W&B: https://wandb.ai
- SwanLab: https://swanlab.cn

## Model Storage

Models saved to `./checkpoints/` as `.zip` files (Stable-Baselines3 format):
- `ppo_checkpoint_N_steps.zip` — Periodic checkpoints (every 10k steps)
- `ppo_final_model.zip` — Final model after training completes
- `ppo_interrupted.zip` — Model saved on Ctrl+C
