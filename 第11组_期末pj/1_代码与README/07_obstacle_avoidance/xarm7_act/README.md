# xArm7 ACT GPU2实验

服务器独立目录：`/home/catlab/xarm7_act_20261116`。只使用物理GPU2，独立`.venv`；GPU0的PushT BID继续运行。

用户指定初始化：`shashuo0104/act-pusht/checkpoints/last/pretrained_model/model.safetensors`，提交`83ebfe795dc05ecf493aa202734ddd73e835bb3f`，206463376字节，SHA256 `0ab8605806082228ba0ac215d7cfda0c1d6f14dbf77a80eb7eb5c3927f8e8930`。

已迁移226个兼容核心张量，重建8个接口张量。原PushT二维动作不直接控制机械臂；目标接口为7关节绝对目标，输入为双RGB、关节位置/速度及命令的3D目标点。完整迁移与零更新接口审计见`artifacts/model_interface_audit.json`。

流程由`run_pipeline.py`串行执行：96训练/16验证无障碍连续专家示范→3000步关节控制适配→160训练/32验证三方块避障示范→6000步微调→冻结模型→50个新独立布局配对评测→同次原始帧视频和区间报告。具体规则见PROTOCOL.md及冻结的artifacts/protocol.json。

三维模型、真实动力学、连续专家无碰撞到达、因果输入、未来padding屏蔽、原始帧/命令连续性和H264导出预检均已通过。所有正式示范必须实际成功并且零碰撞才纳入；拒绝尝试保留，不降低门槛。

本地实时查看：在本工作区运行`server_snapshot/poll_xarm7.ps1`，快照保存到`server_snapshot/xarm7_latest.json`。服务器只读监控为`.venv/bin/python monitor.py`。已经启动的协调器不能重复启动。

选中模型最终保存在`runs/base/best.pt`与`runs/finetune/best.pt`，清单为`artifacts/frozen_models.json`。原始独立评测帧/轨迹位于`evaluation/<模型>/`；报告为FINAL_REPORT.md，视频为videos/及final_videos.zip。

只有`artifacts/status.json`的status=complete，且`artifacts/final_summary.json`存在时，才代表整轮完成。已启动、训练完成或预检通过均不等于独立评测完成。单训练种子结果为探索性。
