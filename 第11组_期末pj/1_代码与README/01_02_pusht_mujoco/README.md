# 任务 1（正常推 T）与任务 2（随机推 T）可运行代码与主权重

本目录整合了基于 MuJoCo / robosuite 的**正常小课程推 T（任务 1：A06 / D02 / V06 / V07）**与**全随机 360° 推 T（任务 2：A07 State-ACT v4 & V08 Vision-ACT v3）**统一可运行代码及主要结果对应权重，并在 `planar_pusht_baseline/` 下附带二维平面 Pymunk Push-T 历史基线代码（无权重，仅作参考）。

## 一、环境准备（Windows / Linux 均支持）

1. 推荐 Python 3.10–3.12（参考实测：Windows 11 / Linux，Python 3.12.10，PyTorch 2.11.0+cu128）。
2. 先按本机 CUDA 版本安装 PyTorch 与 torchvision（参见 https://pytorch.org/get-started/locally/），再安装其余依赖：

```bash
pip install -r requirements.txt
```

3. 渲染后端自动适配：代码已自动根据操作系统设置 `MUJOCO_GL`（Windows 默认 `glfw`，Linux 默认 `egl`），无需手动修改源码。

## 二、已随包放置的主结果模型权重

| 预设名 (`--model`) | 任务与阶段 | 权重相对路径 | 主要指标 |
|---|---|---|---|
| `a06_state_act` | 任务 1 状态最优 (A06) | `act_v2/runs/state_act_v2_150/best.pt` | 小课程独立确认 **50/50 (100%)** |
| `d02_state_dp` | 任务 1 状态 Diffusion (D02) | `round4/runs/precision_diffusion_100k/best.pt` | 独立确认 **46/50 (92%)** |
| `v07_vision_act` | 任务 1 纯视觉 ACT (V07) | `act_v2/runs/vision_act_v2_kp/best.pt` | 独立确认 **45/50 (90%)**（图像置零 0/20） |
| `v06_vision_dp` | 任务 1 纯视觉 Diffusion (V06) | `stage2/runs/vision_diffusion/best.pt` | 独立确认 **45/50 (90%)**（图像置零 0/20） |
| `v08_random_vision_act` | 任务 2 全随机 360° 视觉最优 (V08) | `act_v2/runs/full_random_vision_act_v3/best.pt` | 独立盲测 **92/100 (92%)**（图像置零 0/20） |
| `a07_random_state_act` | 任务 2 全随机 360° 状态最优 (A07) | `act_v2/runs/full_random_state_act_v4/latest.pt` | 独立盲测 **228/250 (91.2%)**，总 **276/300 (92.0%)** |
| *(共享骨干)* | ResNet-18 初始权重（全局仅保留 1 份） | `resnet18-f37072fd.pth` | 供 ACT/Vision 模型加载 |

> **说明**：二维平面 Pymunk Push-T 早期对照（`planar_pusht_baseline/`，A01–A03 / V01–V05）为历史无权重基线，完整训练与评测脚本保留在 `planar_pusht_baseline/` 中供重训参考。

## 三、测试与评估（一键运行）

使用统一入口 `run_eval.py`（加 `--dry-run` 可先离线检查权重与命令）：

```bash
# 1. 任务 1：Pre-LN State-ACT v2 (50/50 = 100%)
python run_eval.py --model a06_state_act

# 2. 任务 1：精度 State-Diffusion (46/50 = 92%)
python run_eval.py --model d02_state_dp

# 3. 任务 1：双相机 Vision-ACT 关键点版 (45/50 = 90%)
python run_eval.py --model v07_vision_act

# 4. 任务 1：双相机 Vision-Diffusion (45/50 = 90%)
python run_eval.py --model v06_vision_dp

# 5. 任务 2：全随机 360° Vision-ACT v3 (92/100 = 92%)
python run_eval.py --model v08_random_vision_act

# 6. 任务 2：全随机 360° State-ACT v4 (盲测 228/250 = 91.2%, 总 276/300 = 92.0%)
python run_eval.py --model a07_random_state_act
```

## 四、数据准备与重新训练步骤

```bash
# 1. GPU 与环境自检
python verify_gpu.py

# 2. 采集小课程精度示范（任务 1）
python precision_collect.py

# 3. 训练任务 1 主模型示例
python -m act_v2.train_state          # State-ACT v2 (A06)
python round4_train.py                # Precision State-Diffusion (D02)
python vision_prepare.py              # 双相机重放数据准备
python -m act_v2.train_vision         # Vision-ACT (V07)
python vision_train.py                # Vision-Diffusion (V06)

# 4. 任务 2 全随机 360° 数据采集与训练
python -m act_v2.full_random_collect  # 采集 360° 状态示范
python -m act_v2.full_random_state    # 训练 State-ACT
python -m act_v2.export_full_rgb_all  # 确定性双视角 RGB 重放
python -m act_v2.full_random_vision   # 训练 Vision-ACT v2/v3
```
