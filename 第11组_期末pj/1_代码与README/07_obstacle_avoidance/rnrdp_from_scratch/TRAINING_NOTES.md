# RNR-DP 训练与评测运行说明

用户已将 RNR-DP 的范围从“仅评测现成权重”改为“允许用官方示范从头训练，再评测三个障碍物的 PushT”。其他算法的训练范围没有改变。

服务器独立目录：`/home/catlab/rnrdp_from_scratch_20261116`。正式流程于北京时间 2026-11-16 20:39:48 启动，入口为 `run_pipeline.py`，物理 GPU2。最终结果以 `training_summary.json`、`results/summary.json` 和 `results/final_audit.json` 为准。

## 数据与方法

官方仓库固定提交 `e1030c9395e77af033161db065e9cb30467aa400`。通过作者下载脚本指定的 Google Drive ZIP，按 HTTP Range 提取了 PushT 的 State H5 和 JSON，经过完整解压、大小和 CRC32 检查。

发布包实际有 714 条轨迹、70,639 个动作步，观测 31 维、动作 6 维。论文表中写的 1000 条轨迹、7 维动作不等于发布文件的实际内容。没有补造、复制或生成额外轨迹。

直接编译并使用原始源码中的 Agent、网络、损失、数据参考采样与推理函数；没有执行作者脚本的命令行主流程。缓存数据与原始采样的 1,556 个样本逐位一致，推理接口与原始流程的动作误差约 6.4e-7。训练保留原始动作和原始补齐方式。两次预检各 50 次更新使用独立的一次性模型，正式训练重新随机初始化。

超参数：H_obs=2、H_exec=1、H_pred=32、32 级 DDPM、epsilon 预测、mix 噪声、laddering 初始化；batch=1024、AdamW lr=1e-4、betas=(0.95,0.999)、weight decay=1e-6，warmup=500，cosine 调度。BF16 autocast 训练，FP32 参数、EMA 和推理。

最大 100,000 次更新；每 10,000 次在独立的 100 个原生 PushT 场景验证。50,000 次后连续三次验证无改善则停止。按原生验证成功率、再按平均最大覆盖率选择 EMA checkpoint。最终三障碍物测试种子不参与选模。

## 最终测试

沿用此前三组已完成测试的环境实现、控制模式、碰撞监测、200 步预算、三个 4 cm 方块，以及同一批 100 个完整初始场景。种子 261116000–261116099。训练选模用的种子 971116100–971116199 与其不同。

成功是覆盖目标达到 90%，且此前机器人或 T 均未接触方块；每个物理子步监测接触。原模型只接收 31 维原生 State，额外 12 维障碍物信息只用于记录。这里测试的是新增障碍物下的泛化，不是带障碍物示范训练或障碍物坐标条件策略。

## 依赖与文件

使用既有仿真环境的 Python `/home/catlab/maniskill_pusht_obstacles_20261116/.venv/bin/python`。额外的 diffusers 0.25.0 与 huggingface-hub 0.25.2 离线安装在本项目 `python_deps/`，没有覆盖原环境。

`models/rnrdp_best.pt` 保存部署用的 EMA 权重和配置；`checkpoints/resume_latest.pt` 额外保存优化器、EMA、调度器、随机数和采样位置。源码会拒绝覆盖已登记的正式训练或最终测试目录。

复现时应使用新的独立输出目录，核验下载和数据哈希，先运行 `audit_rnrdp.py` 与 `smoke_environment.py`，再运行 `run_pipeline.py`。完成后用 `finish_report.py` 审计和打包，`plot_results.py` 生成独立 PNG/SVG 图。

代码与数据来源：[RNR-DP](https://github.com/zhuoqun-chen/rnrdp)、[原始数据脚本](https://github.com/zhuoqun-chen/rnrdp/blob/main/scripts/download/download_ms3_data.sh)。

## 客户端断网后的运行

原训练流程已通过 `start_new_session=True` 独立运行，父进程是服务器 PID 1，无控制终端，训练日志写服务器本地文件。数据、依赖、仿真资产均已位于服务器本地，训练和最终测试不依赖客户端连接。

另有独立的一次性 `offline_finisher.py` 在原流程结束后自动执行结果审计、报告生成和打包；它使用 `/dev/null` 作为输入，输出写 `logs/offline_finisher.log`。保持服务器运行即可，客户端关闭 Codex、断网或关闭 SSH 均不要求重启训练。

重连后可查看 `status.json`（训练）、`results/status.json`（三障碍物测试）、`background_workflow_status.json`（整体后台流程）和 `logs/`。最终报告为 `RNRDP_EVALUATION_REPORT.md`，模型为 `models/rnrdp_best.pt`，交付包为 `rnrdp_delivery.tar.gz`。`background_independence_audit.json` 记录了会话、父进程和日志文件核查。
