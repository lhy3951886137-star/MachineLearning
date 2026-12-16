# 4. 实验结果与可视化（总计 16.86 MB ≤ 500 MB）

本目录汇总第 11 组全部 **7 类核心实验任务** 与 **三任务统一网页工作台** 的主要定量指标总表、关键冻结协议/配置 JSON、90 张高清分析图表以及 40 个代表性仿真与网页演示 MP4 录像。总体积约 **16.86 MB**，远低于课程 500 MB 的上限要求。

## 一、目录结构

| 子目录 / 文件 | 数量 | 说明 |
|---|---:|---|
| `metrics_summary.csv` | 1 | 全部 7 类任务主要定量指标、分母与成功口径总表 |
| `configs/` | 9 | 各任务冻结评测协议、训练配置与发布清单 SHA-256 JSON |
| `charts/` | 90 | 总览主图（`图01`–`图11`）及按任务 1–7 归类的阶段跃升图、消融对比图、关键帧与诊断图 |
| `demos/` | 40 个 MP4 | 覆盖任务 1–7 的 35 个配对仿真对比录像 + `demos/web_workbench/` 中 5 个统一网页工作台实跑录像与原始 `result.json` |

## 二、核心图表索引（`charts/`）

- **总览主图（根目录 `图01`–`图11`）**：覆盖二维平面推 T、小课程推 T、随机推 T 视觉执行、泛化推动 v35/v36 配对、单物块示范规模、三色固定抓红、广域 B0–B4 与跨种子 B3–B2 差值、单物块救回/失败关键帧与训练曲线。
- **`charts/task03_generalized_pushing/`**：`fig06_generalized_pushing_progression.png`（单物体 PointWorld→DP3+ 跃升与多物体 TAMP 跃升总图）、`fig07_v35_vs_v36_paired_comparison.png`（同权重 v35/v36 核心配对对比）。
- **`charts/task06_color_grasp/`**：含 `fig01_G04_color_switching_keyframes.png`、`fig02_G05_G09_ablations_and_B4_diagnosis.png`（G05 扰动恢复 + G09 B0–B4 与 B4 运行时交叉诊断）、`fig03_G10_six_seed_B3_vs_B2_CI.png` 及各阶段布局与评测图。
- **`charts/task07_obstacle_avoidance/`**：含 `fig04_obstacle_failure_breakdown.png`（ManiSkill 三障碍 6 基线失败模式拆解与 xArm7 碰撞减半图）、`fig05_xarm7_finetune_seed1300000_rollout.png` 及关键帧条带图。
- **`charts/task01_normal_pusht/`、`task02_random_pusht/`、`task04_single_grasp/`、`task05_multi_grasp/`**：对应任务的训练曲线、诊断图与双视角关键帧。

## 三、代表性 Demo 录像索引（`demos/`）

### 1. 统一网页工作台实跑录像（`demos/web_workbench/`，对应 PPT 与龚健超报告）
- `Demo_Web_01_B3普通入盒_161步.mp4`（+ `result.json`）：B3 普通布局红块入盒，161 控制步完成并稳定 1.0 s
- `Demo_Web_02_B3红色L型清障入盒_425步.mp4`（+ `result.json`）：B3 红色 L 型拐角先移蓝块再放红块入盒，425 控制步完成
- `Demo_Web_03_随机推T网页实跑_seed30200000_1212步.mp4`（+ `result.json`）：全随机 360° Vision-ACT v3 网页复跑，1212 控制步，覆盖率 95.42%
- `Demo_Web_04_泛化推动普通双物体_19规划步.mp4`（+ `result.json`）：RoboTwin 网页纯几何双物体（六边形 96.2%、正方形 93.7%），19 规划步完成
- `Demo_Web_05_泛化推动随机三物体_seed30200000_95规划步.mp4`（+ `result.json`）：RoboTwin 网页随机三物体（六边形 91.6%、正方形 93.7%、梯形 95.7%，含两种未见形状），95 规划步完成

### 2. 各任务配对仿真对比录像（`demos/`）
- **根目录代表录像**：`Demo_01_平面执行步长.mp4`、`Demo_04_单方块夹取.mp4`、`Demo_05_高效HSV抓红.mp4`、`Demo_06_同场三色指令.mp4`、`Demo_07_旧失败初态救回.mp4`、`Demo_08_两次偏移恢复对照.mp4`
- **`demos/task01_normal_pusht/`**：正常推 T 成功/失败与执行步长对照录像（8 个）
- **`demos/task04_single_grasp/`**：单物块夹取 `act_20_demos_episode_000.mp4` vs `act_50_demos_episode_000.mp4` 同初态配对录像
- **`demos/task05_multi_grasp/`**：固定抓红 `hsv_expert` / `rgb_act` / `mask_act` / `rgb_mask_fusion_act` 同初态四方案对比及高效专家轨迹录像
- **`demos/task06_color_grasp/`**：按颜色夹取恢复与失败诊断录像（4 个）
- **`demos/task07_obstacle_avoidance/`**：ManiSkill 同障碍布局 `seed_261116000` 下 **PPO / RAIN / U-ACT / RNR-DP** 四算法对比录像 + xArm7 避障专家演示录像（8 个）
