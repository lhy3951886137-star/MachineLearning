# RNR-DP 从头训练与三个随机正方体障碍物推 T 评测

已完成 RNR-DP 从随机初始化训练及最终 100 个三障碍物测试回合。RNR-DP 无碰撞成功 **35/100（35%）**，Wilson 95% 区间 [26.4%, 44.7%]；碰撞率 26%，超时率 39%。评测期间优化器更新 0，权重前后指纹一致。

|模型|无碰撞成功率|碰撞率|超时率|来源|
|---|---:|---:|---:|---|
|标准官方 PPO（无示范初始化）|46%|28%|26%|前轮各100回合，原始权重|
|U-ACT 提议网络（ACT 派生，C=0）|22%|28%|50%|前轮各100回合，原始权重|
|官方 RAIN|43%|33%|24%|前轮各100回合，原始权重|
|RNR-DP（本地从头训练）|35%|26%|39%|本轮新增100回合|

每组对应同一批 100 个初始物理场景。前三组引用已完成的评测记录，本轮新增 RNR-DP 100 回合，没有重跑或改写它们的结果。这些现成模型与本地训练模型的训练数据和预算不同，表格不构成严格控制变量的算法排名。

## 训练与 checkpoint

- 固定官方提交：`e1030c9395e77af033161db065e9cb30467aa400`。复用作者未改动的 Agent、UNet、损失、噪声混合采样、EMA 和 Laddering 推理；数据缓存经 1,556 个样本与官方采样逐位比对通过。
- 作者下载脚本指向的原始发布包：714 条 State 轨迹、70,639 个动作步，31 维观测、6 维动作；H5 SHA256：`c1b4b991122bed0b0c18de0b1739a9cf15ec43a538e48bae378f552eb5e9959a`。未生成额外示范。论文表格写 1000 条/7 维动作，与发布包实物存在差异，按实际发布文件记录。
- 从随机初始化训练，训练种子 20261116；参数约 4.53M。正式更新 **100000** 次，停止原因 `predeclared_maximum_budget`。两次预检各 50 次更新使用独立的一次性模型，权重未进入正式训练。
- `obs_horizon=2`、`act_horizon=1`、`pred_horizon=32`、32 个 DDPM 噪声等级、`mix`、`epsilon`、`laddering`；batch 1024、AdamW lr 1e-4、betas (0.95,0.999)、weight decay 1e-6、500 步 warmup + cosine。训练使用 BF16 autocast，参数、EMA、推理保持 FP32。数据动作与末端补齐保留官方实现。
- 预先固定上限 100,000 次更新；每 10,000 次用独立的原生 PushT 100 回合验证；50,000 次之后若连续三次验证无改善则停止。三障碍物最终测试种子未用于选模。
- 部署选中第 **90000** 次更新的 EMA checkpoint，原生验证成功率 **55%**。该验证成绩不是三障碍物测试成绩。
- checkpoint：`models/rnrdp_best.pt`；SHA256：`c3f1aa99fd941eaf65c86da9ef1c6df2c00504584620280a54c7395463901541`。保存字段包含 `ema_agent`、`agent`、`config`、`iteration` 和数据哈希；可由 `RNRPolicy` 加载。

## 三障碍物最终测试条件

使用前轮相同的 PandaStick、`pd_ee_delta_pose` 六维控制、31 维原生 State 输入、三个真实碰撞的 4 cm 正方体，reset 随机放置且回合内固定。每回合最多 200 控制步；种子 261116000–261116099。100 个完整初始物理状态及诊断状态与前轮逐个哈希核对一致。

成功要求 T 与目标覆盖率达到 90%，此前机器人任意连杆和 T 均未接触方块。每个物理子步检查接触冲量，阈值 1e-6 Ns；首次成功、首次碰撞或超时结束该回合。

模型没有新增障碍物输入：43 维记录中的最后 12 维只用于诊断，原模型接收前 31 维。因此结果反映原生 PushT 示范训练后的新增障碍物泛化，不能据此宣称它已学会读取方块位置并主动规划绕行。这是单个本地训练种子的基线，非作者发布的预训练 checkpoint，也非完整的论文多种子复现。

## 审计与文件

已核验训练源码和数据哈希、随机初始权重重建、训练与初始权重的变化、独立验证选模、100 个原始轨迹、状态连续性、动作范围、配对场景以及三段固定种子视频。训练后推理与作者原始流程的最大动作误差为 0。

另做了示范观测的运动学还原核查，31 维观测语义与当前环境一致，最大误差 4.7e-07。发布文件的部分 `env_states[0]` 与 `obs[0]` 存在旧记录器差异；直接按 `obs[0]` 中的关节及物体状态还原后观测自洽。本轮训练只使用原始 `obs/actions`，未使用或改写这些物理状态记录。

- `results/episodes.csv`：100 回合逐项指标；`results/<policy>/seed_*.npz`：状态、动作、覆盖率、控制器目标、初始物理状态。
- `results/videos/`：与正式评测同次运行记录的前三个固定种子视频。
- `training_protocol.json`、`training_summary.json`、`validation_summary.json`：训练配置、预算、选模及来源。
- `logs/training_metrics.jsonl`：训练损失与进度；`validation/`：每次原生验证的 100 回合记录。
- `results/final_audit.json`、`trained_interface_audit.json`：最终审计；`results/paired_comparisons.json`：相同布局的配对 bootstrap 区间。
- `author_data_receipt.json`、`setup_file_manifest.json`：下载与发布包校验。

原始 DP、A2A、原版 ACT 和“PPO+示范初始化”仍不在本轮新增评测中；它们需要对应已训练模型或另行明确训练范围。

官方来源：[代码](https://github.com/zhuoqun-chen/rnrdp)、[数据下载脚本](https://github.com/zhuoqun-chen/rnrdp/blob/main/scripts/download/download_ms3_data.sh)、[论文](https://arxiv.org/html/2502.12724v2)。

服务器目录 `/home/catlab/rnrdp_from_scratch_20261116`。完成时间（北京时间）：2026-11-16T22:22:33.600900+08:00。
