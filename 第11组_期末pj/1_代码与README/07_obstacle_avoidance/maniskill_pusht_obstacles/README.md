# 原始权重直接评测已完成

按用户最新指示，本轮只评测两份原始权重，不微调、不训练新动作头。旧PPO训练及后续ACT训练流程已停止，旧权重与日志保留且未参与本次结果。

GPU2，同一批100个随机三方块推T布局；两份模型各100回合，共200回合；本次优化器更新0。

|原始模型|成功率（95%区间）|碰撞率|平均最大覆盖率|平均终态覆盖率|
|---|---:|---:|---:|---:|
|官方状态PPO|67.0% [57.3%, 75.4%]|29.0%|74.85%|72.72%|
|非官方原始ACT（固定适配）|0.0% [0.0%, 3.7%]|9.0%|21.09%|21.07%|

本次设置下，官方PPO的成功率高67个百分点，配对95%区间为[58, 76]个百分点。

成功要求：150控制步内T覆盖率达到90%，且此前机器人任意连杆或T均未接触任何方块。三个方块均为真实4cm静态物理障碍，位置随机。

非官方ACT原相机标定、原坐标系与原采样频率未随仓库给出。评测严格保留原网络、二维输入/输出、两路240×240RGB、内置归一化及K50/H50；用预先冻结的Panda基座米制XY和固定z=0.024m转换器接入三维任务。本结果是这一适配设置下的零样本迁移表现，包含坐标/视觉域差异，不能直接当作其原训练环境的成功率。

官方PPO读取含T位姿的原31维状态，非官方ACT读取两路RGB和TCP XY；两者原训练数据、模态和预算不同，不能把差异单独归因于PPO/ACT算法。

失败诊断：非官方ACT有91/100回合超时，88/100回合T块最大平面移动不足1cm；官方PPO为4/100回合超时。较低碰撞率还受推进程度差异影响。

交付和复核：
- DIRECT_EVAL_REPORT.md：完整直接评测说明。
- artifacts/direct_eval_protocol.json、direct_eval_source_manifest.json：评测前冻结的模型、相机、坐标与统计规则。
- artifacts/direct_eval_statistics.json：Wilson区间、10000次布局bootstrap配对区间、四震荡指标及推理耗时。
- artifacts/direct_raw_result_audit.json：200回合连续性、同初始状态/全部首帧RGB、ACT FIFO50和实际坐标/动作转换独立核验；末控制步反转计数核验与原统计一致。
- direct_evaluation/episodes.csv、diagnostics.csv：逐回合统计和失败诊断。
- direct_evaluation/<label>/seed_239xxxx.npz/.json：同次逐步物理状态、动作和RGB。
- direct_evaluation/videos/：137个同次原始帧视频；videos.zip为完整压缩包。
- direct_local_receipt.json、direct_download_inventory.json：432个下载文件和全部视频的SHA核验记录。

原模型文件位于vendor/official_ppo.pt及vendor/nonofficial_act/model.safetensors，SHA与用户指定检查点完全一致。

本次直接评测完成判据：artifacts/direct_eval_summary.json的status=complete、optimizer_updates=0、episodes=200；服务器状态为direct_evaluation_complete。此前五项训练注册流程已经用户取消，不按其旧完成条件宣告训练完成。

GPU0的BID项目保持独立。旧训练文档存档在artifacts/cancelled_training_README.md与cancelled_training_REPORT.md。
