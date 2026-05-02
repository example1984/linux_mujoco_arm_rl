# 强化学习项目技术信息

## 1. 强化学习方法

### PPO (Proximal Policy Optimization) - 近端策略优化

**算法特点**：
- 基于 Policy Gradient 的 Actor-Critic 算法
- 通过限制策略更新幅度（clip）提高训练稳定性
- 支持连续动作空间
- 适合机器人控制任务

**PPO 核心公式**：
```
L^CLIP(θ) = E[min(r(θ)A, clip(r(θ), 1-ε, 1+ε)A)]

其中:
- r(θ) = π_θ(a|s) / π_θ_old(a|s)  (新旧策略比率)
- A = 优势函数 (Advantage)
- ε = clip 范围 (默认 0.2)
```

**超参数配置**：

| 参数 | 值 | 说明 |
|------|-----|------|
| `learning_rate` | 3e-4 | 学习率 |
| `n_steps` | 2048 | 每次更新收集的步数 |
| `batch_size` | 64 | 批大小 |
| `n_epochs` | 10 | 每次更新的 epoch 数 |
| `gamma` | 0.99 | 折扣因子 |
| `gae_lambda` | 0.95 | GAE lambda 参数 |
| `clip_range` | 0.2 | PPO clip 范围 |

**训练配置**：

| 参数 | 值 | 说明 |
|------|-----|------|
| `total_timesteps` | 50,000 | 总训练步数（目标值） |
| `checkpoint_freq` | 10,000 | 模型保存频率 |

**参数关系说明**：

- `total_timesteps` 是目标值，实际步数会向上取整到 `n_steps` 的整数倍
- 计算：`ceil(total_timesteps / n_steps) × n_steps`
- 例如：50,000 ÷ 2,048 = 24.4 → 取整 25 次 → 实际 51,200 步

---

## 2. 模型架构

### MultiInputActorCriticPolicy

适用于 Dict 类型观测空间（如 Fetch 环境）。

**网络结构**：

```
┌─────────────────────────────────────────────────────────────┐
│                    Actor-Critic Policy                       │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  输入 (Dict):                                                │
│  ├── achieved_goal: (3,)   物体当前位置                      │
│  ├── desired_goal: (3,)    目标位置                          │
│  └── observation: (25,)    机器人状态 + 物体状态              │
│                                                              │
│  Features Extractor:                                         │
│  └── CombinedExtractor                                       │
│      ├── achieved_goal → Flatten → (3,)                     │
│      ├── desired_goal → Flatten → (3,)                      │
│      └── observation → Flatten → (25,)                      │
│      → Concat → (31,)                                       │
│                                                              │
│  ┌─────────────────────┐    ┌─────────────────────┐         │
│  │   Policy Network    │    │   Value Network     │         │
│  │   (Actor)           │    │   (Critic)          │         │
│  ├─────────────────────┤    ├─────────────────────┤         │
│  │ Linear(31 → 64)     │    │ Linear(31 → 64)     │         │
│  │ Tanh()              │    │ Tanh()              │         │
│  │ Linear(64 → 64)     │    │ Linear(64 → 64)     │         │
│  │ Tanh()              │    │ Tanh()              │         │
│  │ Linear(64 → 4)      │    │ Linear(64 → 1)      │         │
│  └─────────────────────┘    └─────────────────────┘         │
│           ↓                          ↓                       │
│      Action (4,)               Value (1,)                    │
│   [x, y, z, gripper]          状态价值估计                    │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

**参数统计**：
- Policy Network: ~4,500 参数
- Value Network: ~4,500 参数
- 总计: ~9,000 参数

---

## 3. 模型存储

### 存储位置

```
linux_mujoco_arm_rl/
└── checkpoints/
    ├── ppo_checkpoint_10000_steps.zip
    ├── ppo_checkpoint_20000_steps.zip
    ├── ppo_checkpoint_30000_steps.zip
    ├── ppo_final_model.zip          # 最终模型
    └── ppo_interrupted.zip          # 中断时保存
```

### 存储格式

**格式**: `.zip` 文件（Stable-Baselines3 标准格式）

**内部结构**：
```
ppo_final_model.zip
├── policy.pth          # PyTorch 模型权重
├── optimizer.pth       # 优化器状态
├── config.yml          # 模型配置
└── pytorch_variables.pkl  # 其他变量
```

**底层格式**: PyTorch (`.pth`)

---

## 4. 模型使用

### 加载模型

```python
from stable_baselines3 import PPO
import gymnasium as gym
import gymnasium_robotics

# 创建环境
env = gym.make('FetchPickAndPlace-v4')

# 加载训练好的模型
model = PPO.load("./checkpoints/ppo_final_model")

# 进行推理
obs, _ = env.reset()
action, _ = model.predict(obs, deterministic=True)
obs, reward, terminated, truncated, info = env.step(action)
```

### 继续训练

```python
# 加载模型继续训练
model = PPO.load("./checkpoints/ppo_checkpoint_10000_steps")
model.learn(total_timesteps=50000)
```

### 导出为 ONNX (可选)

```python
import torch
from stable_baselines3 import PPO

model = PPO.load("./checkpoints/ppo_final_model")

# 创建示例输入
dummy_input = {
    'observation': torch.randn(1, 25),
    'achieved_goal': torch.randn(1, 3),
    'desired_goal': torch.randn(1, 3),
}

# 导出为 ONNX
torch.onnx.export(
    model.policy,
    (dummy_input,),
    "policy.onnx",
    input_names=['observation', 'achieved_goal', 'desired_goal'],
    output_names=['action', 'value'],
)
```

---

## 5. 项目对比

### 灵巧手 vs 机械臂

| 特性 | 灵巧手 (dex_rl) | 机械臂 (arm_rl) |
|------|----------------|-----------------|
| **环境** | 自定义 ShadowHand | Gymnasium-Robotics Fetch |
| **动作空间** | 24 维 (关节角度) | 4 维 (x, y, z, gripper) |
| **观测空间** | 54 维 | 25 维 + 6 维 goal |
| **难度** | 高 | 低 |
| **适用场景** | 复杂操作研究 | RL 学习入门 |

### 可用环境

**Fetch 机器人环境** (从简单到难)：

| 环境 | 任务 | 难度 | 推荐顺序 |
|------|------|------|---------|
| `FetchReach-v4` | 到达目标位置 | ★☆☆ | 1 |
| `FetchPush-v4` | 推动物体到目标 | ★★☆ | 2 |
| `FetchPickAndPlace-v4` | 抓取并放置 | ★★★ | 3 |
| `FetchSlide-v4` | 滑动物体到目标 | ★★★ | 4 |

---

## 6. 参考资料

- [PPO 论文](https://arxiv.org/abs/1707.06347)
- [Stable-Baselines3 文档](https://stable-baselines3.readthedocs.io/)
- [Gymnasium-Robotics 文档](https://robotics.farama.org/)
- [MuJoCo 文档](https://mujoco.readthedocs.io/)

---

---

# 附录

## Q&A

### 模型输入数据类型说明

**Q: 模型的输入都是什么类型的数据？为什么没有图像数据？物体怎么定位？**

**A: 模型输入全是数值型状态向量，没有图像数据。**

#### 输入数据详情

| 输入 | 维度 | 数据类型 | 内容 |
|------|------|---------|------|
| `observation` | 25 | float | 机器人状态 + 物体状态 |
| `achieved_goal` | 3 | float | 物体当前位置 (x, y, z) |
| `desired_goal` | 3 | float | 目标位置 (x, y, z) |

**observation (25维) 具体内容**：
```
维度 0-2:   末端执行器位置 (gripper position)
维度 3-5:   物体位置 (object position)
维度 6-8:   物体速度 (object velocity)
维度 9-17:  夹爪状态 (gripper state)
维度 18-24: 关节状态 (joint state)
```

#### 物体定位原理：仿真 vs 真实机器人

| 场景 | 物体定位方式 |
|------|-------------|
| **MuJoCo 仿真** | 直接获取真实状态（privileged state） |
| **真实机器人** | 需要视觉系统（相机 + 目标检测） |

**仿真中的"特权信息"**：

```
MuJoCo 仿真器直接提供：
┌─────────────────────────────────────┐
│  物体真实位置: (1.45, 0.70, 0.42)    │  ← 直接给模型
│  机器人关节角度: [...]              │
│  末端执行器位置: [...]              │
└─────────────────────────────────────┘
```

这就是**状态观测（State-based Observation）**：
- 仿真器直接告诉模型物体的 xyz 坐标
- 不需要图像识别
- 这是仿真环境的特权信息

#### 如果要用图像？

需要**视觉强化学习（Visual RL）**：

```
图像输入方案：
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  RGB-D 相机   │ ──→ │  CNN 编码器   │ ──→ │  PPO 策略   │
│  (图像数据)   │     │  (特征提取)   │     │  (决策)     │
└──────────────┘     └──────────────┘     └──────────────┘
```

但图像输入会增加：
1. **计算成本** - 图像处理比数值向量慢得多
2. **训练难度** - 需要更多样本才能收敛
3. **复杂度** - 需要设计视觉架构（CNN, ResNet 等）

#### 学习建议

| 阶段 | 方案 | 推荐程度 | 说明 |
|------|------|---------|------|
| **入门** | 状态观测（当前） | ⭐⭐⭐⭐⭐ | 输入简单，训练快速，专注学习 RL 算法 |
| **进阶** | 图像观测 | ⭐⭐⭐ | 添加 CNN 编码器，使用 `CnnPolicy` |
| **高级** | 预训练视觉模型 | ⭐⭐ | 使用 CLIP、MAE 等预训练模型 |

**总结**：当前项目不使用图像，是因为 MuJoCo 仿真器直接提供物体的真实位置坐标，这是学习强化学习最简单直接的方式。真实机器人部署时需要添加视觉系统，但那是更高级的应用场景。


### 监控平台参数记录

本项目使用 TensorBoard 和 W&B 进行训练监控。

#### 关键概念

| 概念 | 值 | 说明 |
|------|-----|------|
| `n_steps` | 2048 | PPO rollout 步数，收集这么多步后更新一次策略 |
| `rollout` | 1 次 rollout = 2048 steps | 一次策略更新周期 |
| `total_timesteps` | 50,000 | 总训练步数 |
| 总 rollout 次数 | 50,000 ÷ 2048 ≈ 25 次 | |

**记录时机**：
- **每 rollout**：每 2048 步，策略更新时（推荐用于 scalar 和 histogram）
- **每 N rollout**：每 N×2048 步（用于 image 等开销大的）

---

#### TensorBoard 数据分类

TensorBoard 通过不同的 API 记录不同类型的数据：

```python
# 标量（曲线图）
writer.add_scalar("category/name", value, step)

# 直方图（分布图）
writer.add_histogram("category/name", data, step)

# 图像
writer.add_image("category/name", image_array, step)
```

**命名规则**：用 `/` 分隔会自动创建层级结构，例如 `"train/loss"` → 分类 `train`，card `loss`

---

##### 一、SB3 自动记录 - SCALARS

这些是 Stable-Baselines3 自动记录的标量，无需手动编写代码：

| 分类 | 参数名 | 说明 | 计算公式 | 价值 |
|------|--------|------|----------|------|
| `rollout/` | `ep_len_mean` | 平均回合长度 | `mean(episode_lengths)` | ⭐⭐⭐⭐⭐ |
| | `ep_rew_mean` | 平均回合奖励 | `mean(episode_rewards)` | ⭐⭐⭐⭐⭐ |
| | `success_rate` | 成功率 | `successful_episodes / total_episodes` | ⭐⭐⭐⭐⭐ |
| `time/` | `fps` | 训练速度 | `total_timesteps / time_elapsed` | ⭐⭐⭐ |
| `train/` | `approx_kl` | 近似 KL 散度 | `mean(kl_divergence)` | ⭐⭐⭐⭐ |
| | `clip_fraction` | PPO 裁剪比例 | `mean(\|ratio - 1\| > clip_range)` | ⭐⭐⭐ |
| | `clip_range` | 裁剪范围 | `ε` (固定值，默认 0.2) | ⭐ |
| | `entropy_loss` | 熵损失 | `-mean(π(a\|s) × log(π(a\|s)))` | ⭐⭐⭐⭐ |
| | `explained_variance` | 解释方差 | `1 - Var(y - ŷ) / Var(y)` | ⭐⭐⭐ |
| | `learning_rate` | 学习率 | `lr` (固定值或衰减) | ⭐⭐ |
| | `loss` | 总损失 | `policy_loss + vf_coef × value_loss - ent_coef × entropy_loss` | ⭐⭐⭐⭐ |
| | `policy_gradient_loss` | 策略梯度损失 | `-mean(min(ratio × A, clip(ratio) × A))` | ⭐⭐⭐ |
| | `std` | 动作标准差 | `exp(log_std)` | ⭐⭐⭐⭐ |
| | `value_loss` | 价值函数损失 | `mean((V(s) - R)²)` | ⭐⭐⭐ |

---

##### 二、手动记录 - SCALARS（每 rollout）

设 `actions` 为当前 rollout 中的所有动作，shape 为 `(2048, 4)`，其中 `actions[:, 0]` 为 X 方向，`actions[:, 1]` 为 Y 方向，`actions[:, 2]` 为 Z 方向，`actions[:, 3]` 为夹爪。

| 参数名 | 说明 | 计算公式 | 价值 |
|--------|------|----------|------|
| `action/x_mean` | X方向动作均值 | `mean(actions[:, 0])` | ⭐⭐⭐⭐⭐ |
| `action/x_std` | X方向动作标准差 | `std(actions[:, 0])` | ⭐⭐⭐⭐⭐ |
| `action/y_mean` | Y方向动作均值 | `mean(actions[:, 1])` | ⭐⭐⭐⭐⭐ |
| `action/y_std` | Y方向动作标准差 | `std(actions[:, 1])` | ⭐⭐⭐⭐⭐ |
| `action/z_mean` | Z方向动作均值 | `mean(actions[:, 2])` | ⭐⭐⭐⭐⭐ |
| `action/z_std` | Z方向动作标准差 | `std(actions[:, 2])` | ⭐⭐⭐⭐⭐ |
| `action/gripper_mean` | 夹爪动作均值 | `mean(actions[:, 3])` | ⭐⭐⭐⭐ |
| `action/gripper_std` | 夹爪动作标准差 | `std(actions[:, 3])` | ⭐⭐⭐⭐ |

---

##### 三、手动记录 - HISTOGRAMS（每 rollout）

| 参数名 | 说明 | 数据来源 | 数据量 | 价值 |
|--------|------|----------|--------|------|
| `action_dist/x` | X方向动作分布 | `actions[:, 0]` | 2048 个值 | ⭐⭐⭐⭐ |
| `action_dist/y` | Y方向动作分布 | `actions[:, 1]` | 2048 个值 | ⭐⭐⭐⭐ |
| `action_dist/z` | Z方向动作分布 | `actions[:, 2]` | 2048 个值 | ⭐⭐⭐⭐ |
| `action_dist/gripper` | 夹爪动作分布 | `actions[:, 3]` | 2048 个值 | ⭐⭐⭐⭐ |
| `network_weights/*` | 网络权重分布 | `policy.named_parameters()` | 各层参数 | ⭐⭐ |

**网络权重详细列表**：
- `action_net.bias`, `action_net.weight` - Actor 网络输出层
- `value_net.bias`, `value_net.weight` - Critic 网络输出层
- `log_std` - 对数标准差
- `mlp_extractor.policy_net.0/2.bias/weight` - 策略网络隐藏层
- `mlp_extractor.value_net.0/2.bias/weight` - 价值网络隐藏层

---

##### 四、手动记录 - IMAGES（每 5 rollout）

| 参数名 | 说明 | 价值 |
|--------|------|------|
| `image/env_render` | 环境渲染图像 | ⭐⭐⭐⭐ |

---

#### W&B 记录参数

W&B 通过 `wandb.log()` 记录数据，自动同步 TensorBoard 数据。

| 参数名称 | 说明 | 记录时机 |
|---------|------|---------|
| `timesteps` | 当前训练步数 | 每 rollout |
| `episode_reward` | 回合奖励 | 每回合结束 |
| `episode_length` | 回合长度 | 每回合结束 |

**注意**：W&B 的 X 轴默认显示 `_step`（记录点索引），不是实际训练步数。要查看正确步数，请在图表中切换 X 轴为 `timesteps`。

---

#### 访问方式

| 平台 | 访问地址 | 说明 |
|------|---------|------|
| TensorBoard | http://localhost:6006 | 本地访问，训练时自动启动 |
| W&B | https://wandb.ai | 云端访问，需登录账户 |

---

#### 记录次数统计

| 类型 | 记录时机 | 总记录次数（50k步训练） |
|------|---------|----------------------|
| SB3 Scalar | 每 rollout | 约 25 次 |
| 手动 Scalar | 每 rollout | 约 25 次 |
| Histogram | 每 rollout | 约 25 次 |
| Image | 每 5 rollout | 约 5 次 |

