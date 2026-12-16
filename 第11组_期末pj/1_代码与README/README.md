# 1. 代码与 README（环境、数据准备、训练与测试步骤及成员分工）

本目录收录第 11 组全部 **7 类核心实验任务** 与 **三任务统一网页工作台** 的完整可运行源码，与 `../2_模型权重/` 严格分目录存放，避免重复占用空间。

## 一、子目录说明

| 子目录 | 对应任务与内容 | 子目录详细说明 |
|---|---|---|
| `01_02_pusht_mujoco/` | 任务 1（正常推 T：State-ACT / State-DP / Vision-ACT / Vision-DP，含二维 Pymunk 历史基线）与任务 2（全随机 360° State-ACT v4 / Vision-ACT v3） | [`01_02_pusht_mujoco/README.md`](01_02_pusht_mujoco/README.md) |
| `03_generalized_pushing/` | 任务 3（泛化推动：DP3+ 4 路路由 + TAMP `unified_v36/v35`、`teacher-frozen`、`PointWorld-runtime`、243 项单元测试） | [`03_generalized_pushing/README.md`](03_generalized_pushing/README.md) |
| `04_05_06_robosuite_grasping/` | 任务 4（单物块 Lift ACT）、任务 5（三色固定抓红 HSV 专家与 RGB/Mask/融合 ACT）、任务 6（按颜色夹取 G04–G10 与广域 B3） | [`04_05_06_robosuite_grasping/README.md`](04_05_06_robosuite_grasping/README.md) |
| `07_obstacle_avoidance/` | 任务 7A（ManiSkill 三障碍推 T：O01 PPO/ACT、O02 PPO/U-ACT/RAIN、O03 RNR-DP 含 33 MB H5 训练数据）与任务 7B（MuJoCo xArm7 避障到达 X01） | [`07_obstacle_avoidance/README.md`](07_obstacle_avoidance/README.md) |
| `08_unified_web_workbench/` | 三任务统一网页仿真工作台与 B3 抓取入盒/L 型清障扩展（源自 `github.com/bananagong/robot-final` 提交 `8422715`，含 `website/`、`pj7/`、`colorlift_place/`） | [`08_unified_web_workbench/README.md`](08_unified_web_workbench/README.md) 与 [`pj7/README.md`](08_unified_web_workbench/pj7/README.md) |
| `setup_weights.py` | 可选辅助脚本：一键将 `../2_模型权重/` 的 36 个权重硬链接/符号链接/复制到代码原始相对路径及网页工作台目录 | 见下文 |

## 二、权重路径自动解析与可选链接脚本

1. **统一入口开箱即用**：`01_02_pusht_mujoco/run_eval.py`、`03_generalized_pushing/run_eval_demo.sh`、`04_05_06_robosuite_grasping/run_demo.py` 及 `07_obstacle_avoidance/` 主评测脚本均已更新，优先查找本地路径，若不存在则自动定位至 `../2_模型权重/`。
2. **直接调用底层脚本或启动统一网页工作台**：若需运行各模块内部训练/评测子脚本或 `08_unified_web_workbench/`，只需执行一次：
   ```bash
   python setup_weights.py --mode hardlink --include-workbench
   ```
   （Windows NTFS 与 Linux ext4 下硬链接几乎瞬间完成且不占用额外磁盘空间；跨分区可改为 `--mode copy` 或 `--mode symlink`。）

## 三、成员分工概览

- **龚健超（24300720110）**：`08_unified_web_workbench/` 统一网页前端设计、B3 抓取入盒与 L 型清障方案及云端联调交付。
- **刘浩宇（25303090082）**：`04_05_06_robosuite_grasping/` 任务 6（G04–G10）、`07_obstacle_avoidance/` 任务 7（O01–O04, X01）、`03_generalized_pushing/` 任务 3（PointWorld → DP3+ → TAMP v35/v36）。
- **李宜聪（24300720171）**：`01_02_pusht_mujoco/` 状态-推 T（小课程 A04–A06/D01–D02 与全随机 360° A07 v1–v4）数据核对、复现与分析。
- **杨程棋（24300720190）**：`01_02_pusht_mujoco/` 视觉-推 T（V06–V08 双相机 RGB 训练、变步长与停滞恢复、1 秒保持测试）。
- **孔令祺（24300720196）**：`04_05_06_robosuite_grasping/` 任务 4 & 5（G01 单物块 Lift ACT、G02 三色固定抓红、G03 高效 HSV 专家）整理分析、云端复现与课堂汇报统筹。

> 注：视觉推 T 报告表 9 中杨程棋个人本地的保持测试统计辅助脚本（`compare.py`、`budget.py`、`hold/hold.py`）未归档于总览主库，但主模型 `full_random_vision_act_v3/best.pt` 及核心视觉推理/执行源码 `act_v2/full_random_vision.py`、`act_v2/full_random_env.py`、`act_v2/model.py` 均已完整收录。
