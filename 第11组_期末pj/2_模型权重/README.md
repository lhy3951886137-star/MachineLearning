# 2. 模型权重（36 个主结果权重与无需权重方法说明）

本目录按照“**提交主要结果对应的权重；无需权重的方法请注明**”的要求，集中存放本组全部 7 类核心任务的 **36 个冻结主结果模型权重（合计 4.27 GB）**，剔除了重复 ResNet-18 副本、中间过程消融与 smoke 检查点。所有权重的精确字节数与 SHA-256 指纹见 [`WEIGHTS_MANIFEST.csv`](WEIGHTS_MANIFEST.csv)，可通过根目录 `python verify_package.py` 一键逐字节核验。

---

## 一、已随包提交的主结果权重总表（36 个）

| 任务模块 | 方法与版本 | 权重路径（相对本目录） | 体积 | 主要代表指标 |
|---|---|---|---:|---|
| **公共视觉骨干** | ResNet-18 ImageNet 初始权重（全局仅存 1 份） | `01_02_pusht_mujoco/resnet18-f37072fd.pth` | 44.66 MB | 视觉推 T / 夹取共享骨干 |
| **任务 1 正常推 T** | Pre-LN State-ACT v2 (A06) | `01_02_pusht_mujoco/act_v2/runs/state_act_v2_150/best.pt` | 116.04 MB | 独立测试 **50/50 (100.0%)** |
| **任务 1 正常推 T** | 精度微推 T State-Diffusion (D02) | `01_02_pusht_mujoco/round4/runs/precision_diffusion_100k/best.pt` | 51.48 MB | 独立测试 **46/50 (92.0%)** |
| **任务 1 正常推 T** | 双相机 Vision-ACT 关键点版 (V07) | `01_02_pusht_mujoco/act_v2/runs/vision_act_v2_kp/best.pt` | 462.11 MB | 独立测试 **45/50 (90.0%)**，置零 0/20 |
| **任务 1 正常推 T** | 双相机 Vision-Diffusion (V06) | `01_02_pusht_mujoco/stage2/runs/vision_diffusion/best.pt` | 394.22 MB | 独立测试 **45/50 (90.0%)**，置零 0/20 |
| **任务 2 随机推 T** | 全随机 360° Vision-ACT v3 (V08) | `01_02_pusht_mujoco/act_v2/runs/full_random_vision_act_v3/best.pt` | 625.38 MB | 盲测 **92/100 (92.0%)**，1s 保持 **91/100** |
| **任务 2 随机推 T** | 全随机 360° State-ACT v4 (A07) | `01_02_pusht_mujoco/act_v2/runs/full_random_state_act_v4/latest.pt` | 462.03 MB | 独立盲测 **228/250 (91.2%)**，总 **276/300 (92.0%)** |
| **任务 3 泛化推动** | DP3+ 4 路路由集成（12 组完整纯几何主权重） | `03_generalized_pushing/policies/G-*/best.pt`（12 组） | 997.45 MB | 多物体 **356/388 (91.8%)**；单物体 **223/240 (92.9%)**；未见形状 **65/72 (90.3%)** |
| **任务 3 泛化推动** | PointWorld 4A 安全盾微调头（可选） | `03_generalized_pushing/policies/delta-4a/best.pt` | 41.68 MB | 可选 4A 模式用（默认纯几何模式无需外部底座） |
| **任务 4 单物块夹取** | Lift ACT 20 条示范对照 (G01) | `04_05_06_robosuite_grasping/experiments/lift_act_v1/act_20/policy.pt` | 67.53 MB | 独立测试 **13/20 (65.0%)** |
| **任务 4 单物块夹取** | Lift ACT 50 条示范主模型 (G01) | `04_05_06_robosuite_grasping/experiments/lift_act_v1/act_50/policy.pt` | 67.53 MB | 独立测试 **16/20 (80.0%)** |
| **任务 5 多物块夹取** | 固定抓红 Mask-ACT 最优学习策略 (G02) | `04_05_06_robosuite_grasping/experiments/colorlift_v1/mask/policy.pt` | 67.54 MB | 独立测试 **29/30 (96.7%)** |
| **任务 6 按颜色夹取** | 共享颜色条件 ACT 基础模型 (G04) | `04_05_06_robosuite_grasping/experiments/colorlift_conditional_v1/model/policy.pt` | 67.61 MB | 独立测试 **142/150 (94.7%)**，0 错色 |
| **任务 6 按颜色夹取** | 抗扰恢复 ACT 主权重 (G05/G06 复用) | `04_05_06_robosuite_grasping/experiments/colorlift_recovery_v1/model/policy.pt` | 67.59 MB | 洁净 **150/150**；两次 3 cm 外扰 **90/90 (100%)** |
| **任务 6 按颜色夹取** | 广域 B2 平衡采样主对照 (G09) | `04_05_06_robosuite_grasping/experiments/colorlift_broad_act_round1/models/B2_balanced_s44/policy.pt` | 67.60 MB | 首轮 **5372/5376 (99.93%)**；6 种子均值 **99.7675%** |
| **任务 6 按颜色夹取** | 广域 B3 seed44 最优主权重 (G09/G10) | `04_05_06_robosuite_grasping/models/main_frozen_reference_seed44/policy.pt` | 71.96 MB | 首轮 **5376/5376 (100.0%)**；6 种子均值 **99.8636%** |
| **任务 7A 避障推 T** | O01 官方 3D PPO & 非官方 RGB-ACT | `07_obstacle_avoidance/maniskill_pusht_obstacles/vendor/{official_ppo.pt,nonofficial_act/model.safetensors}` | 197.98 MB | PPO **67/100**；RGB-ACT 0/100（负面基线） |
| **任务 7A 避障推 T** | O02 官方 6D PPO / U-ACT / RAIN (flow+heads) | `07_obstacle_avoidance/multi_algo_direct_eval/models/{official_ppo_pose.pt,pusht/{uact,flow,heads}.pt}` | 74.08 MB | PPO **46/100**；RAIN **43/100**；U-ACT 22/100 |
| **任务 7A 避障推 T** | O03 RNR-DP 从头训练 90k EMA | `07_obstacle_avoidance/rnrdp_from_scratch/models/rnrdp_best.pt` | 34.70 MB | 成功 **35/100**，碰撞最低 **26/100** |
| **任务 7B 避障到达** | X01 MuJoCo xArm7 RGB-ACT (`base` / `finetune`) | `07_obstacle_avoidance/xarm7_act/runs/{base,finetune}/best.pt` | 394.08 MB | 碰撞 **50/50 → 25/50**，误差 33.32→23.07 cm（0/50 成功） |

---

## 二、无需权重 / 无新增权重 / 外部预训练底座方法说明

以下实验方法或阶段**不需要训练权重**或未产生新主权重，在此明确注明：

1. **任务 4/5/6 公共仿真底座（G00）**：纯 MuJoCo/robosuite 环境定义与通用工具脚本，**无需模型权重**。
2. **任务 5 多物块固定抓红 HSV+OSC 解析专家与高效专家（G02/G03）**：基于双相机 OpenCV HSV 颜色分割与操作空间解析控制，**无需任何神经网络权重**，30 局独立测试达成 **30/30 (100%)**，高效版平均控制步数由 96.00 降至 77.10（节省 19.69%）。
3. **统一网页工作台 B3 抓取入盒控制器（`08_unified_web_workbench/colorlift_place/`）**：因入盒视觉策略微调版在独立 120 局测试仅成功 1/120 未达上线门槛，网页工作台默认采用**无需权重的规则示范与 L 型拐角清障控制器**（普通布局 161 步、L 型清障 425 步入盒稳定 1.0 s）。
4. **任务 6 广域布局封存协议（G08）**：纯 192/48/768 广域布局采样与防泄漏划分协议阶段，**未训练新模型权重**。
5. **任务 7A ACT 后训练调研（O04）**：源码与控制接口审计阶段，**未训练新模型权重**。
6. **任务 1 二维平面 Pymunk Push-T 历史基线（A01–V05）**：作为三维 MuJoCo 推 T 之前的方法探索基线，完整源码已保留在 `1_代码与README/01_02_pusht_mujoco/planar_pusht_baseline/`，原服务器早期过程权重未纳入本精简主包。
7. **任务 3 可选 4A 安全盾底座与历史 PointWorld 探索（W01–W07）**：任务 3 正式交付采用 **12 组 DP3+ 权重组成的纯几何自洽模式**，**完全无需外部底座**即可独立运行；仅在显式开启可选 `--shield-4a` 安全盾时，才需另行下载约 13 GB 的 PointWorld `large-droid+behavior` 开源预训练底座。
