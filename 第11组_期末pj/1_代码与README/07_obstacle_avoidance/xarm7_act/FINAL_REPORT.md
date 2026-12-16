# xArm7 ACT三方块避障独立布局评测

完成时间：2026-11-16T11:20:41.354020+08:00。物理GPU2；训练种子42。

初始化来自用户指定shashuo0104/act-pusht，固定revision83ebfe795dc05ecf493aa202734ddd73e835bb3f。该策略原为二维PushT，迁移226个核心张量、重建8个接口张量；不是现成xArm7策略。
机器人采用官方MuJoCo Menagerie xArm7完整碰撞网格。三个10cm固定立方障碍在三维工作空间随机位置/朝向；至少一个阻断直接关节插值路径。不是抓取任务，目标是无碰撞到达命令的3D目标点。

|模型|成功率|碰撞率|最终位置误差m|平均步数|推理ms/次|
|---|---:|---:|---:|---:|---:|
|base|0.0%|100.0%|0.3332|4.8|29.26|
|finetune|0.0%|50.0%|0.2307|148.2|14.17|

成功率Wilson95%，其他均值和差值按50个共同独立布局bootstrap10000次。完整区间见artifacts/final_statistics.json。单训练种子，仅探索性；额外微调更新数与障碍数据同时变化，不将收益全部归于数据本身。

base为迁移初始化后经无障碍控制适配的模型；finetune再使用合格三方块连续示范。两者都只读当前双RGB、7关节位置/速度和命令目标，未读取障碍真值或回退到专家。归一化只拟合base_train并固定复用。未来padding屏蔽损失。

同次原始帧与动作：/home/catlab/xarm7_act_20261116/evaluation/<模型>/seed_130xxxx.json/.npz。
模型清单：/home/catlab/xarm7_act_20261116/artifacts/frozen_models.json。
失败及固定前5布局视频：/home/catlab/xarm7_act_20261116/videos；压缩包final_videos.zip。

如finetune选模保留step0父模型，catalog会明确alias，结果不作为独立策略重复证据。全部最终布局均未用于训练、归一化或选模。未用最终结果调参或更换模型。
