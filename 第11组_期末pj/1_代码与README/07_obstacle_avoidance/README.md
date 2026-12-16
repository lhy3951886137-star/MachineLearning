# 任务 7（避障推 T 与 xArm7 避障到达）可运行代码与主权重

本目录整合了任务 7 下的两类避障实验与 4 个完整可运行子工程：
- **任务 7A（ManiSkill3 PandaStick 三 4 cm 障碍推 T）**：
  - `maniskill_pusht_obstacles/`（O01）：官方 3D PPO（67/100）与非官方 RGB-ACT（0/100）零样本评测，同时提供共享三障碍环境定义 `obstacle_env.py`
  - `multi_algo_direct_eval/`（O02）：6D 位姿官方 PPO（46/100）、RAIN（43/100）、U-ACT（22/100）同 100 布局零样本评测
  - `rnrdp_from_scratch/`（O03）：RNR-DP 从头训练（**已随包附带 33.3 MB 原生 H5 训练数据**，成功 35/100，碰撞最低 26/100）
- **任务 7B（MuJoCo xArm7 三 10 cm 障碍到达）**：
  - `xarm7_act/`（X01）：RGB-ACT 无障碍预训 `base`（碰撞 50/50）与三障碍微调 `finetune`（碰撞降至 25/50，误差 33.32→23.07 cm）

> **跨机兼容性修复**：本提交版已彻底移除原服务器上的硬件锁与绝对路径：
> - 移除 `maniskill_pusht_obstacles/common.py` 与 `xarm7_act/common.py` 中对服务器特定 GPU UUID、PCI 总线号与物理 GPU 2 的硬编码断言；
> - 将 `multi_algo_direct_eval/evaluate_frozen.py` 与 `rnrdp_from_scratch/rnr_core.py` 中的 `/home/catlab/...` 替换为相对同级目录路径；
> - `xarm7_act/environment.py` 已自动适配 Windows (`glfw`) 与 Linux (`egl`)。

## 一、环境准备

### 1. 任务 7A（ManiSkill3：O01 / O02 / O03，推荐 Linux + NVIDIA GPU + Vulkan）
```bash
conda create -n maniskill-obs python=3.10 -y
conda activate maniskill-obs
# 安装匹配 CUDA 的 PyTorch，然后安装：
pip install -r requirements_maniskill.txt
```

### 2. 任务 7B（MuJoCo xArm7：X01，Linux / Windows 均可）
```bash
conda create -n xarm7-act python=3.10 -y
conda activate xarm7-act
# 安装匹配本机的 PyTorch + torchvision，然后安装：
pip install -r requirements_xarm7.txt
```

## 二、已随包放置的主结果权重

| 子工程 | 权重相对路径 | 对应指标（无碰撞成功 / 碰撞 / 超时） |
|---|---|---|
| O01 | `maniskill_pusht_obstacles/vendor/official_ppo.pt` | **67 / 32 / 1**（100 局，3D 位置增量） |
| O01 | `maniskill_pusht_obstacles/vendor/nonofficial_act/model.safetensors` | 0 / 100 对照基线 |
| O02 | `multi_algo_direct_eval/models/official_ppo_pose.pt` | **46 / 28 / 26**（100 局，6D 位姿增量） |
| O02 | `multi_algo_direct_eval/models/pusht/flow.pt` + `heads.pt` | **43 / 33 / 24**（RAIN，100 局） |
| O02 | `multi_algo_direct_eval/models/pusht/uact.pt` | 22 / 28 / 50（U-ACT，100 局） |
| O03 | `rnrdp_from_scratch/models/rnrdp_best.pt` | **35 / 26 / 39**（碰撞最低 26%，100 局） |
| X01 | `xarm7_act/runs/base/best.pt` | 碰撞 50/50，误差 33.32 cm，成功 0/50 |
| X01 | `xarm7_act/runs/finetune/best.pt` | **碰撞降至 25/50**，误差降至 23.07 cm，成功 0/50 |

> **注**：O04（ACT 后训练调研）未执行新权重训练，无对应权重。

## 三、训练与测试命令

### O01：ManiSkill 三障碍推 T（官方 PPO 与非官方 ACT 直接评测）
```bash
cd maniskill_pusht_obstacles
CUDA_VISIBLE_DEVICES=0 python direct_evaluate.py
```

### O02：ManiSkill 三障碍多算法冻结评测（PPO / U-ACT / RAIN）
```bash
cd multi_algo_direct_eval
# 先冒烟验证，再执行完整 100 布局评测
CUDA_VISIBLE_DEVICES=0 python evaluate_frozen.py --smoke
CUDA_VISIBLE_DEVICES=0 python evaluate_frozen.py
```

### O03：RNR-DP 从头训练与三障碍评测（数据已内置在 `data/trajectory.state.pd_ee_delta_pose.cpu.h5`）
```bash
cd rnrdp_from_scratch
# 直接评测随包最优权重
CUDA_VISIBLE_DEVICES=0 python evaluate_rnrdp.py --checkpoint models/rnrdp_best.pt --output results/recheck
# 或使用随包 H5 数据从头训练
CUDA_VISIBLE_DEVICES=0 python train_rnrdp.py
```

### X01：MuJoCo xArm7 三障碍避障到达（评估 & 重新训练）
```bash
cd xarm7_act
# 1. 环境冒烟
python smoke.py
# 2. 评估无障碍基线与障碍微调主权重（50 独立布局）
python evaluate.py --label base
python evaluate.py --label finetune
# 3. 采集与重新训练（可选）
python collect.py
python train.py --stage base
python train.py --stage finetune
```
