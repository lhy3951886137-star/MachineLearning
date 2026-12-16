# 第11组 机器学习课程期末项目——机器人接触丰富桌面操作仿真平台

> 复旦大学《机器学习》课程期末大作业提交包（指导老师：丁文超，2026 年 12 月）  
> 团队开源仓库与统一工作台基准：`https://github.com/bananagong/robot-final`（提交 `8422715`）

本提交包严格按照课程提交规范**分 5 个一级目录整理**，完整覆盖本组在 **MuJoCo/robosuite**、**RoboTwin 2.0/SAPIEN**、**ManiSkill3** 与 **Pymunk** 平台上完成的 **7 类机器人操作实验任务**（1. 正常推 T、2. 随机 360° 推 T、3. 多物体与未见形状泛化推动、4. 单物块夹取、5. 三色固定抓红、6. 按颜色指令多物块夹取及抓取入盒、7. 避障推 T 与避障到达）以及**三任务统一网页仿真工作台**。

---

## 一、提交包目录结构（严格对应提交要求 1–5）

```text
第11组_期末pj/
├── README.md                          # 本总说明（项目概览、成员分工、环境/数据/训练/测试、权重与可视化总览）
├── verify_package.py                  # 一键离线自检脚本（7 项自动校验：目录规范、36 权重 SHA-256、语法、体积、单测）
├── 1_代码与README/                    # 【要求 1】全部可运行源码、统一网页工作台与各模块 README
│   ├── README.md                      # 代码总说明（环境、数据准备、训练与测试步骤、成员分工）
│   ├── setup_weights.py               # 可选脚本：一键将 2_模型权重/ 硬链接或复制到代码原相对路径
│   ├── 01_02_pusht_mujoco/            # 任务 1（正常推T）+ 任务 2（随机360°推T）完整代码
│   ├── 03_generalized_pushing/        # 任务 3（泛化推动 DP3+ TAMP unified_v36/v35）代码与 243 项单元测试
│   ├── 04_05_06_robosuite_grasping/   # 任务 4（单物块）+ 任务 5（多物块）+ 任务 6（按颜色多物块）代码
│   ├── 07_obstacle_avoidance/         # 任务 7A（ManiSkill 三障碍推T O01-O03，含 33 MB 训练数据）+ 7B（xArm7 X01）
│   └── 08_unified_web_workbench/      # 三任务统一网页工作台与 B3 抓取入盒扩展（website/、pj7/、colorlift_place/）
├── 2_模型权重/                        # 【要求 2】全部 36 个主结果模型权重（4.27 GB）+ 无需权重方法说明
│   ├── README.md                      # 主权重索引及全部无需权重/历史无权重方法详细说明
│   ├── WEIGHTS_MANIFEST.csv           # 36 个权重路径、字节数与 SHA-256 校验清单
│   ├── 01_02_pusht_mujoco/            # 任务 1 & 2 主权重（7 个，含 1 份共享 ResNet-18 骨干）
│   ├── 03_generalized_pushing/        # 任务 3 主权重（12 组 DP3+ 路由权重 + 可选 delta-4a 微调头）
│   ├── 04_05_06_robosuite_grasping/   # 任务 4、5、6 主权重（7 个，含广域最优 B3 seed44）
│   └── 07_obstacle_avoidance/         # 任务 7 主权重（9 个：O01/O02/O03 与 X01 base/finetune）
├── 3_每位成员的报告/                  # 【要求 3】5 位成员个人期末报告（统一命名“姓名_学号_期末报告.pdf”）
│   ├── 龚健超_24300720110_期末报告.pdf
│   ├── 刘浩宇_25303090082_期末报告.pdf
│   ├── 李宜聪_24300720171_期末报告.pdf
│   ├── 杨程棋_24300720190_期末报告.pdf
│   └── 孔令祺_24300720196_期末报告.pdf
├── 4_实验结果与可视化/                # 【要求 4】指标总表、冻结配置、分析图表与 Demo 视频（合计约 16.86 MB ≤ 500 MB）
│   ├── README.md                      # 指标、配置、图表与 Demo 详细目录
│   ├── metrics_summary.csv            # 全部 7 类任务主要定量指标总表
│   ├── configs/                       # 冻结协议、训练配置与发布清单 JSON（9 份）
│   ├── charts/                        # 总览主图与各任务分析图表（90 张）
│   └── demos/                         # 任务仿真录像与统一网页工作台实跑 Demo（40 个 MP4）
└── 5_Pre材料/                         # 【要求 5】课堂展示最终定稿 PPT
    └── 机器人操作仿真_ACT三任务汇报.pptx
```

---

## 二、小组成员名单与分工

各成员的个人贡献、原始数据口径、AI 使用说明及引用来源均在 `3_每位成员的报告/` 各自报告中有完整记录，汇总如下：

| 姓名 | 学号 | 负责任务与核心贡献 | 个人报告 |
|---|---|---|---|
| **龚健超** | `24300720110` | **统一工作台与抓取入盒工程交付**：负责三任务（B3 抓取、ACT-PushT、RoboTwin 泛化推动）统一网页前端设计与交互迭代；提出固定容器抓取入盒与 L 型拐角清障方案，复现并推动解决黄色拐角搬运腕关节限位问题；负责云端 GPU/相机/三项服务联调、GitHub 仓库（`bananagong/robot-final`）及一键启动交付。 | `3_每位成员的报告/龚健超_24300720110_期末报告.pdf` |
| **刘浩宇** | `25303090082` | **按颜色多物块夹取、避障基准与泛化推动全流程**：独立完成（1）任务 6 按颜色夹取（G04 颜色条件嵌入、G05 外扰宏目标重标注 90/90、G06 事件提速、G07 空间 OOD、G08–G10 广域 B0–B4 与 6 种子 64,512 回合确认 99.86%）；（2）任务 7 避障推 T（ManiSkill O01–O04、RNR-DP 重训）与 xArm7 避障到达（X01 微调减碰 50% 及 SAT 几何分离修复）；（3）任务 3 泛化推动（PointWorld W01–W05 → DP3+ Q01 → TAMP `unified_v35/v36` Q02、IK 后缘死区与 38° 手腕改造、Success-Only 清洗、388 场评测 91.8%）。 | `3_每位成员的报告/刘浩宇_25303090082_期末报告.pdf` |
| **李宜聪** | `24300720171` | **第一部分：状态-推 T（State-ACT / State-Diffusion）**：负责小课程（100/150 条）与全随机 360°（1,006 条）状态推 T 数据划分与无泄漏核验；复现并核查 A06 Pre-LN State-ACT v2（50/50 = 100%）、D02 精度 State-Diffusion（46/50 = 92%）与 A07 全随机 State-ACT v4（盲测 228/250 = 91.2%、总 276/300 = 92.0%）权重与 SHA-256；完成初始角分桶统计、Wilson 区间分析与典型失败剖析。 | `3_每位成员的报告/李宜聪_24300720171_期末报告.pdf` |
| **杨程棋** | `24300720190` | **第二部分：视觉-推 T（Vision-ACT / Vision-Diffusion，V06–V08）**：负责俯视+腕部双相机 RGB 数据构建与轨迹级划分（938 训练/34 验证，含 90 条视觉纠偏示范）；完成小课程双相机 Vision-ACT 与 Vision-Diffusion 对照（45/50，图像置零 0/20）；训练全随机 360° Vision-ACT v1–v3，设计变步长（14/18/16/20）与停滞重采样恢复（82/100 → 92/100），并完成停推后 1 秒持续对齐稳定性测试（91/100）。 | `3_每位成员的报告/杨程棋_24300720190_期末报告.pdf` |
| **孔令祺** | `24300720196` | **第三部分：单物块夹取与三色固定抓红（G01–G03）及汇报统筹**：负责 G01 单物块 Lift ACT（20 vs 50 示范：13/20 → 16/20）、G02 三色固定抓红（HSV 专家 30/30 与 RGB/Mask/融合 ACT 27/29/28 对比）及 G03 高效 HSV 专家提效（平均步数 96.00 → 77.10，节省 19.69%）的代码整理、同初态配对与失败归因；参与云端环境配置与工作台复现；负责最终课堂汇报中泛化推动及系统展示、讨论与总结。 | `3_每位成员的报告/孔令祺_24300720196_期末报告.pdf` |

---

## 三、助教一键离线自检（推荐第一步运行）

在安装了 Python 3.10–3.12 与 PyTorch（及 NumPy / SciPy / Shapely）的 Windows 或 Linux 环境中，进入本目录执行：

```bash
python verify_package.py
```

脚本将自动完成 **7 项校验**：
1. 检查 5 个一级目录、5 份成员报告命名规范（`姓名_学号_期末报告.pdf`）与 Pre PPT 存在；
2. 逐字节校验 `2_模型权重/WEIGHTS_MANIFEST.csv` 中全部 **36 个主模型权重**的字节数与 SHA-256；
3. 对 `1_代码与README/` 下全部 Python 源码执行语法编译检查；
4. 检查可运行代码中无硬编码个人路径或服务器 GPU 锁；
5. 检查 `4_实验结果与可视化/` 总体积严格 **≤ 500 MB**（实测约 **16.86 MB**）；
6. 验证任务 1/2 与任务 4/5/6 统一启动脚本可直接从 `2_模型权重/` 自动解析全部 12 组预设权重；
7. 运行任务 3（`03_generalized_pushing`）全部 **243 项单元测试**（跨平台免仿真器通过）。

---

## 四、环境配置、数据准备、训练与测试步骤

### 1. 运行环境总览

| 代码模块（`1_代码与README/` 下） | 覆盖任务 | 仿真引擎 | 建议环境 | 依赖安装 |
|---|---|---|---|---|
| `01_02_pusht_mujoco/` | 任务 1、2 | MuJoCo 3.3.7 + robosuite 1.5.2 | Win / Linux (Py 3.10–3.12) | 先装匹配 CUDA/CPU 的 PyTorch，再 `pip install -r requirements.txt` |
| `03_generalized_pushing/` | 任务 3 | RoboTwin 2.0 + SAPIEN（单测免仿真） | 单测 Win/Linux；仿真 Linux GPU | `pip install -r requirements.txt`；仿真见 `env_refs/RoboTwin2-服务器安装记录.md` |
| `04_05_06_robosuite_grasping/` | 任务 4、5、6 | MuJoCo 3.3.7 + robosuite 1.5.2 | Linux GPU EGL / Win (Py 3.11) | `pip install -r requirements.txt -r requirements-act.txt && pip install scipy==1.17.1 && pip install -e .` |
| `07_obstacle_avoidance/` | 任务 7A / 7B | ManiSkill3 (7A) / MuJoCo xArm7 (7B) | 7A Linux GPU+Vulkan；7B Win/Linux | `pip install -r requirements_maniskill.txt` / `pip install -r requirements_xarm7.txt` |
| `08_unified_web_workbench/` | 三任务统一网页工作台 + 入盒 | Node.js 22/24 + MuJoCo + RoboTwin | 前端 Win/Linux；后端 Ubuntu GPU | 前端 `cd website && npm ci`；后端见 `pj7/README.md` |

> **跨平台渲染适配**：MuJoCo 相关模块已自动区分平台（Windows 默认 `MUJOCO_GL=glfw`，Linux 默认 `MUJOCO_GL=egl`），且已清除所有服务器绝对路径与特定 GPU 锁。

### 2. 数据准备与严格划分（防数据泄漏）

- **任务 1 & 2（推 T）**：小课程采用 100/150 条去噪专家轨迹（按轨迹划分 128 训练 / 22 验证，独立测试种子 `9200000–9200049`）；全随机 360° 状态推 T 采用 1,006 条轨迹（含 3 轮 DAgger，开发 50 局 + 独立盲测 250 局 `30200000–30400099`）；全随机视觉推 T 重放 972 条双相机 RGB 轨迹（轨迹级划分 938 训练 / 34 验证，独立盲测 100 局）。
- **任务 3（泛化推动）**：由 39/40 对齐教师与 Success-Only 清洗 DAgger 生成 471 条纯成功轨迹（5,855 步）及台边/三角形/旁物子集；训练仅见 7 种形状，梯形、六边形、非对称形 3 种完全留出用于零样本测试；多物体全量评测覆盖 176 正常 + 96 随机开发 + 116 独立盲测 = 388 场。
- **任务 4、5、6（夹取）**：G01 单物块使用 20/50 训练 + 10 验证轨迹，测试种子 `5000–5019`；G02 固定抓红使用 100 训练 + 20 验证，测试种子 `40000–40029`；G07–G10 按**桌面几何布局**划分（防止颜色互换泄漏），广域协议 G08/G09 为 192 训练布局（1,728 示范）/ 48 验证布局（432 示范）/ 768 封存测试布局（5,376 回合/模型），G10 使用全新 768 布局 × 6 组随机种子（64,512 回合）。
- **任务 7（避障）**：O01/O02 为冻结权重零样本 100 布局评测（种子 `261116000–099`）；O03 内置 714 条原生无障碍示范（`data/trajectory.state.pd_ee_delta_pose.cpu.h5`，33.3 MB）从头训练 100k 步；X01 采集 96 无障碍 + 160 三障碍轨迹并在 50 独立布局（`1300000–1300049`）评测。

### 3. 训练与测试快速命令

> **权重自动定位说明**：所有统一启动脚本均已支持**直接读取 `2_模型权重/`**，无需重复拷贝 4.27 GB 权重。如需直接运行底层子脚本或启动统一网页工作台，可先在根目录执行一次 `python 1_代码与README/setup_weights.py --mode hardlink --include-workbench`（NTFS/ext4 硬链接零额外磁盘占用）。

```bash
# 任务 1 & 2：MuJoCo 推 T（自动读取 2_模型权重/01_02_pusht_mujoco/）
cd 1_代码与README/01_02_pusht_mujoco
python run_eval.py --model a06_state_act          # 小课程 State-ACT v2 (50/50 = 100%)
python run_eval.py --model d02_state_dp           # 小课程 State-Diffusion (46/50 = 92%)
python run_eval.py --model v07_vision_act         # 小课程 Vision-ACT 关键点版 (45/50 = 90%)
python run_eval.py --model v06_vision_dp          # 小课程 Vision-Diffusion (45/50 = 90%)
python run_eval.py --model v08_random_vision_act  # 全随机 360° Vision-ACT v3 (盲测 92/100)
python run_eval.py --model a07_random_state_act   # 全随机 360° State-ACT v4 (盲测 228/250)
# 数据采集与重训：python precision_collect.py / python -m act_v2.train_state / python round4_train.py / python -m act_v2.full_random_vision

# 任务 3：泛化推动 DP3+ TAMP（243 项单测 Win/Linux 通用；闭环仿真自动读取 2_模型权重/03_generalized_pushing/）
cd ../03_generalized_pushing
python run_tests.py
ROBOTWIN_ROOT=/path/to/RoboTwin bash run_eval_demo.sh 88203012 3
# 重训入口：source/pointworld_dp3/train.py、train_bystander_r6.py、train_triangle_fullrand.py

# 任务 4、5 & 6：MuJoCo/robosuite 夹取（自动读取 2_模型权重/04_05_06_robosuite_grasping/）
cd ../04_05_06_robosuite_grasping
python run_demo.py --task smoke --gpu 0
python run_demo.py --task task4_lift50 --gpu 0 --episodes 5
python run_demo.py --task task5_hsv_expert --gpu 0           # 无需权重，解析专家 30/30
python run_demo.py --task task5_mask_act --gpu 0 --episodes 5
python run_demo.py --task task6_b3 --gpu 0 --color red       # 广域 B3 最优主模型（red/yellow/blue）
# 重训入口：python -m lift_act.collect / lift_act.train / colorlift.collect / colorlift.run / colorlift.broad_act.train

# 任务 7：避障推 T & xArm7 避障到达（自动读取 2_模型权重/07_obstacle_avoidance/）
cd ../07_obstacle_avoidance/maniskill_pusht_obstacles && CUDA_VISIBLE_DEVICES=0 python direct_evaluate.py
cd ../multi_algo_direct_eval && CUDA_VISIBLE_DEVICES=0 python evaluate_frozen.py --smoke
cd ../rnrdp_from_scratch && CUDA_VISIBLE_DEVICES=0 python evaluate_rnrdp.py --checkpoint ../../../2_模型权重/07_obstacle_avoidance/rnrdp_from_scratch/models/rnrdp_best.pt --output results/recheck
cd ../xarm7_act && python smoke.py && python evaluate.py --label finetune

# 三任务统一网页工作台（需先执行 setup_weights.py --include-workbench）
cd ../../08_unified_web_workbench
# 后端（Ubuntu GPU）：bash pj7/serve.sh
# 前端（Windows / Linux）：cd website && npm ci && node server.mjs（或双击 website/启动云端工作台.cmd）
```

---

## 五、模型权重与无需权重方法总览

详见 [`2_模型权重/README.md`](2_模型权重/README.md) 与 [`2_模型权重/WEIGHTS_MANIFEST.csv`](2_模型权重/WEIGHTS_MANIFEST.csv)：
- **已随包提交**：全部 **36 个主结果权重**（总计 **4.27 GB**），覆盖任务 1–7 全部核心学习模型，逐字节校验 SHA-256。
- **无需权重 / 无新增权重的方法（已明确注明）**：
  1. **G00 robosuite+ACT 公共仿真底座**：纯环境与工具脚本，无需模型权重；
  2. **G02/G03 解析 HSV+OSC 视觉专家与高效专家**：纯颜色分割与操作空间解析控制，**无需权重**（30/30 = 100%，步数省 19.69%）；
  3. **G08 广域布局封存协议**：纯布局采样与数据集划分阶段，未训练新权重；
  4. **O04 ACT 后训练调研**：源码与接口可行性审计阶段，未训练新权重；
  5. **统一网页工作台 B3 抓取入盒控制器（`colorlift_place/`）**：因入盒视觉微调模型独立闭环仅 1/120 未达上线条件，网页入盒默认采用**无需权重的规则示范控制器**（含 L 型拐角清障，普通 161 步 / L 型 425 步）；
  6. **任务 1 二维平面 Pymunk Push-T（A01–V05）**：历史基线对照阶段，完整源码保留在 `1_代码与README/01_02_pusht_mujoco/planar_pusht_baseline/`，主提交聚焦三维 MuJoCo 最终模型；
  7. **任务 3 可选 4A 安全盾底座**：本包已含 12 组完整纯几何 DP3+ 权重及 `delta-4a/best.pt` 微调头，默认纯几何模式**无需外部底座**即可独立运行（三体盲测 21/24 = 87.5%）；仅启用 `--shield-4a` 时需另行挂载约 13 GB PointWorld 开源预训练底座。

---

## 六、实验结果、可视化、AI 使用与引用说明

- **实验结果与可视化**：见 [`4_实验结果与可视化/README.md`](4_实验结果与可视化/README.md)，包含定量指标总表（`metrics_summary.csv`）、9 份冻结协议配置、90 张分析图表以及 40 个代表性仿真与网页实跑 MP4 录像，总体积约 **16.86 MB**（远低于 500 MB 限制）。
- **AI 工具使用声明**：项目开发与报告整理中，小组成员合理使用了 OpenAI Codex、ChatGPT、Claude Code 等 AI 辅助工具用于工程脚本编写、日志核对、图表排版与文字润色；所有核心实验设计、方案决策、物理与规划逻辑核验均由成员人工完成，所有实验数值与图表均直接来自仿真器原始冻结日志与实测复现，AI 未伪造或修改任何实验数据（详见各成员个人报告）。
- **主要引用来源**：ACT (Zhao et al., RSS 2023)、Diffusion Policy (Chi et al., RSS 2023)、DP3 (Ze et al., RSS 2024)、DAgger (Ross et al., AISTATS 2011)、PointWorld (arXiv:2601.03782)、RoboTwin 2.0 (Chen et al., 2025)、MuJoCo (Todorov et al., IROS 2012)、robosuite (Zhu et al., 2020)、ManiSkill3 (Tao et al.)、RAIN / RNR-DP 官方仓库等。
