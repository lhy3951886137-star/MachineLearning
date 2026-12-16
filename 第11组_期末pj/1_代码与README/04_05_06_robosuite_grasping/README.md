# 任务 4（单物块夹取）、任务 5（多物块夹取）与任务 6（按颜色多物块夹取）可运行工程

本目录将任务 4、5、6 共用的 MuJoCo / robosuite + ACT 仿真底座（`lift_act/`、`colorlift/`、`catlab_assets/`、`third_party/act/`）与各阶段主要结果权重整合为一个**开箱即用、无需手动叠放目录**的完整 Python 工程。

> **跨机兼容性修复**：
> - `scripts/run_b3.py` 已解除原仓库“仅允许 GPU 1/2”限制，默认 `--gpu 0`，支持任意 GPU 编号及 `--gpu -1`（CPU 回退）。
> - `lift_act/env.py`、`colorlift/env.py`、`catlab_assets/verify.py` 已根据操作系统自动选择 `MUJOCO_GL`（Windows 用 `glfw`，Linux 用 `egl`）。

## 一、环境准备

推荐 Conda Python 3.11（Linux GPU EGL 或 Windows 本地 OpenGL 均可运行）：

```bash
conda create -n robosuite-act python=3.11 -y
conda activate robosuite-act
# 先按本机 CUDA/CPU 安装 PyTorch + torchvision（参考: torch==2.6.0 torchvision==0.21.0）
python -m pip install -r requirements.txt -r requirements-act.txt
python -m pip install scipy==1.17.1
python -m pip install -e .
```

验证环境与资产：
```bash
python run_demo.py --task smoke --gpu 0
```

## 二、已随包放置的主结果权重（及无需权重方法说明）

| 任务与阶段 | 方法 | 权重路径 / 状态 | 主要指标 |
|---|---|---|---|
| 任务 4 (G00) | robosuite + ACT 公共仿真底座 | **无需权重** | 支撑任务 4/5/6 全部仿真与训练 |
| 任务 4 (G01) | 单方块 Lift ACT（20 vs 50 示范） | `experiments/lift_act_v1/act_20/policy.pt`<br>`experiments/lift_act_v1/act_50/policy.pt` | 20 条 **13/20 (65%)**<br>50 条 **16/20 (80%)** |
| 任务 5 (G02/G03) | 高效 HSV+OSC 解析专家（固定抓红） | **无需权重**（内置于 `colorlift/`） | **30/30 (100%)**，步数较旧版 -19.7% (77.1 步) |
| 任务 5 (G02) | 三色同场固定抓红 Mask-ACT（最优学习策略） | `experiments/colorlift_v1/mask/policy.pt` | **29/30 (96.7%)** |
| 任务 6 (G04) | 共享颜色条件 ACT（基础指令切换） | `experiments/colorlift_conditional_v1/model/policy.pt` | **142/150 (94.7%)**，0 错色 |
| 任务 6 (G05/G06) | 抗扰恢复 ACT（G06 事件效率复用同权重） | `experiments/colorlift_recovery_v1/model/policy.pt` | 洁净 **150/150 (100%)**、两次 3 cm 外扰 **90/90 (100%)**；事件效率节步 3.35 步 |
| 任务 6 (G09) | 广域三色 B2 平衡采样主对照 | `experiments/colorlift_broad_act_round1/models/B2_balanced_s44/policy.pt` | 首轮 **5372/5376 (99.93%)**；6 种子均值 **99.77%** |
| 任务 6 (G09/G10) | **广域三色 B3 seed44 最优主模型 (`λ_rel=0.1`)** | `models/main_frozen_reference_seed44/policy.pt` | 首轮 **5376/5376 (100%)**；6 种子 32,256 回合均值 **99.8636%** |

> **注**：G08（广域布局封存协议）仅定义划分协议与数据采集，未训练新权重。

## 三、测试与一键 Demo（推荐助教直接运行）

```bash
# 任务 6 最优主模型 B3（单场景闭环抓取红/黄/蓝块，输出视频、steps.csv 与 metadata.json）
python run_demo.py --task task6_b3 --gpu 0 --color red
python run_demo.py --task task6_b3 --gpu 0 --color yellow
python run_demo.py --task task6_b3 --gpu 0 --color blue

# 任务 5 高效 HSV 专家（无需模型权重，直接运行）
python run_demo.py --task task5_hsv_expert --gpu 0

# 任务 5 最优学习策略 Mask-ACT（默认跑 5 场快速验证，可改 --episodes 30 跑全量）
python run_demo.py --task task5_mask_act --gpu 0 --episodes 5

# 任务 4 单物块 Lift ACT（50 条示范主模型，可改 --episodes 20 跑全量）
python run_demo.py --task task4_lift50 --gpu 0 --episodes 5
```

（任何命令加 `--dry-run` 均可离线验证权重完整性并打印精确子命令。）

## 四、数据准备与完整重新训练步骤

```bash
# 任务 4：单物块 Lift ACT 采集、训练与评测
python -m lift_act.verify_env
python -m lift_act.collect --gpu 0 --count 50 --val-count 10
python -m lift_act.train --demos 50 --steps 6000
python -m lift_act.evaluate --demos 50 --gpu 0 --split test --episodes 20 --query-every 5

# 任务 5：三色同场固定抓红（HSV + RGB/Mask ACT）
python -m colorlift.verify --gpu 0
python -m colorlift.collect --gpu 0 --train-count 100 --val-count 20
python -m colorlift.run --gpus 0 --steps 8000

# 任务 6：按颜色条件切换 -> 抗扰恢复 -> 广域 B2/B3 训练入口
# - G04: python -m colorlift.conditional_collect / conditional_train / conditional_final
# - G05: python -m colorlift.recovery_collect / recovery_train / recovery_final
# - G06: python -m colorlift.event_efficiency
# - G09/G10: python -m colorlift.broad_act.train / evaluate 及 colorlift.repro_confirm
```
