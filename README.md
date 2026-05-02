# MuJoCo Robotic Arm RL Project

基于 MuJoCo 和 Stable-Baselines3 的机械臂抓取强化学习项目。

## 环境说明

使用 Gymnasium-Robotics 提供的 Fetch 机器人环境：

| 环境 | 任务 | 难度 |
|------|------|------|
| `FetchReach-v4` | 机械臂到达目标位置 | 简单 |
| `FetchPush-v4` | 推动物体到目标位置 | 中等 |
| `FetchPickAndPlace-v4` | 抓取物体放到目标位置 | 较难 |
| `FetchSlide-v4` | 滑动物体到目标位置 | 较难 |

## 项目结构

```
linux_mujoco_arm_rl/
├── train.py              # 训练脚本
├── train_parallel.py     # 多环境并行训练
├── assets/               # MuJoCo 模型文件
│   ├── fetch/            # Fetch 机械臂 MJCF 模型
│   │   ├── robot.xml         # 机械臂定义
│   │   ├── pick_and_place.xml # 抓取放置场景
│   │   ├── push.xml          # 推动场景
│   │   ├── reach.xml         # 到达场景
│   │   ├── slide.xml         # 滑动场景
│   │   └── shared.xml        # 共享资源
│   ├── stls/             # STL 网格模型
│   │   └── fetch/            # Fetch 机械臂 3D 模型
│   └── textures/         # 纹理贴图
├── checkpoints/          # 模型保存目录
├── logs/                 # TensorBoard 日志
├── RL_information.md     # 强化学习技术文档
└── README.md
```

## 快速开始

### 安装依赖

```bash
pip install gymnasium-robotics stable-baselines3 wandb tensorboard
```

### 开始训练

```bash
# 无头模式（默认，训练快）
python train.py

# 有头模式（实时可视化，训练慢）
python train.py --render
```

### 多环境并行训练

```bash
python train_parallel.py  # 4个环境并行
```

### 监控平台

训练启动后，自动开启以下监控：

**TensorBoard**:
- 自动启动：训练时自动在后台启动
- 访问地址：http://localhost:6006
- 手动启动：`tensorboard --logdir ./logs --port 6006`

**W&B (Weights & Biases)**:
- 自动同步：通过 `sync_tensorboard=True` 自动同步 TensorBoard 数据
- 访问地址：https://wandb.ai

## 动作空间

Fetch 机器人使用 4 维连续动作空间：
- `[x, y, z]`: 末端执行器的位置增量
- `[gripper]`: 夹爪开合程度

## 观测空间

- `observation` (25维): 机器人状态 + 物体状态
- `achieved_goal` (3维): 当前物体位置
- `desired_goal` (3维): 目标位置
