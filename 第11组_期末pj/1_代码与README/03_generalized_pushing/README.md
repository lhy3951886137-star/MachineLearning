# 任务 3（泛化推动：DP3+ TAMP `unified_v36 / unified_v35`）可运行代码与主权重

本目录包含多物体与未见形状推移泛化系统 **`unified_v36`（正式交付最优，356/388 = 91.8%）** 与 **`unified_v35`（封存随机双体最高，56/60 = 93.3%）** 的完整源码、**12 组 DP3+ 路由集成主权重**、PointWorld 4A 安全盾微调头（`delta-4a/best.pt`）、`teacher-frozen/` 与 `PointWorld-runtime/` 依赖、封存种子清单与 **243 项单元测试**。

> **跨机兼容性修复**：本提交版已修复 Windows 缺失 `fcntl` 的问题（`source/pointworld_dp3/__init__.py` 自动兼容），并移除了 `rollout.py` 中对服务器特定 GPU UUID 的强制校验，支持在任意单卡/多卡环境直接运行。

## 一、环境准备

1. **运行 243 项单元测试（Windows / Linux 均可直接运行，无需 RoboTwin 仿真器）**：

```bash
pip install -r requirements.txt
```

2. **运行完整闭环仿真（需 Linux + NVIDIA GPU + RoboTwin 2.0 / SAPIEN）**：
   请参考 `env_refs/RoboTwin2-服务器安装记录.md` 配置 RoboTwin 2.0 与 SAPIEN 环境。

## 二、一键单元测试（243/243 通过，推荐助教优先验证）

```bash
python run_tests.py
```

该脚本自动配置 `PYTHONPATH` 并运行 `source/pointworld_dp3/test_*.py` 全部 243 项单元测试（涵盖几何接触脱困、Tarjan SCC 依赖环检测、TAMP 暂存规划、子目标与 DP3+ 策略接口）。

## 三、主要权重与路由配方（纯几何模式完整自洽）

`policies/` 下全部 12 组 DP3+ 权重与 `manifest.json` 逐字节 SHA-256 一致：
- **通用集成（6 组）**：`G-fullrand-clean-r2`, `G-fullrand-clean`, `G-merged-r1`, `G-v3-r0`, `G-v4-r0`, `G-v4-r1`
- **台边/全随机（3 组）**：`G-multi-edge-r4a`, `G-multi-edge-r4b`, `G-triangle-fullrand-r3`
- **旁物感知（3 组）**：`G-bystander-r5b`, `G-bystander-r6a`, `G-bystander-r6b`
- **可选 4A 安全盾微调头（1 组）**：`policies/delta-4a/best.pt`（43.7 MB）
  - **纯几何模式（默认推荐，不加 `--shield-4a`）**：完全不依赖外部 13 GB `base-4a` 底座，开箱即用，且实测性能相当、推理更快（纯几何三物体盲测 21/24 = 87.5%）。
  - 如需启用 `--shield-4a`，需另行挂载 PointWorld `large-droid+behavior` 预训练底座（详见 `env_refs/新机携带与缺项清单.md`）。

## 四、闭环仿真测试与训练步骤（Linux GPU + RoboTwin）

### 1. 一键单场多物体闭环仿真（默认 `unified_v36`，3 物体全随机 `seed=88203012`）

```bash
ROBOTWIN_ROOT=/path/to/RoboTwin bash run_eval_demo.sh 88203012 3
```

### 2. 训练入口参考

- 单物体 / 通用 DP3+ 策略训练：`source/pointworld_dp3/train.py`
- 旁物感知增强训练：`source/pointworld_dp3/train_bystander_r6.py`、`train_bystander_r7.py`
- 三角形 / 台边专项训练：`source/pointworld_dp3/train_triangle_fullrand.py`、`train_multi_edge_r4.py`

## 五、核心评测指标汇总（`reports/` 保存完整 JSON）

| 评测分组 | `unified_v36` | `unified_v35` |
|---|---:|---:|
| 正常多物体总计（176 场） | **163/176 (92.6%)** | 161/176 (91.5%) |
| 随机多物体开发组（96 场） | **91/96 (94.8%，扰动 18)** | 90/96 (93.8%，扰动 24) |
| 封存全随机双物体盲测（60 场） | 55/60 (91.7%) | **56/60 (93.3%)** |
| 纯几何独立三物体盲测（24 场） | **21/24 (87.5%)** | 20/24 (83.3%) |
| 全部多物体总计（388 场） | **356/388 (91.8%)** | 355/388 (91.5%) |
| 单物体全随机零回归（240 场 / 未见形 72 场） | **223/240 (92.9%) / 65/72 (90.3%)** | — |
