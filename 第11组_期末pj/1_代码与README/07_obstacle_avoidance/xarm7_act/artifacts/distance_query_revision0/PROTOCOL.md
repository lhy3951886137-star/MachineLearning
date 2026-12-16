# xArm7 ACT迁移、三方块避障与独立布局评测

只使用用户指定的物理GPU2。GPU0上的PushT BID及其模型、源码、配置和结果不修改。独立目录/home/catlab/xarm7_act_20261116和独立Python环境。

初始化采用用户提供的shashuo0104/act-pusht/checkpoints/last/pretrained_model/model.safetensors，固定revision83ebfe795dc05ecf493aa202734ddd73e835bb3f，206463376字节，SHA256 0ab8605806082228ba0ac215d7cfda0c1d6f14dbf77a80eb7eb5c3927f8e8930。原2维状态、2维动作无法直接控制xArm7；保留226个兼容核心张量、重建4个输入/输出线性层共8个张量。架构保留512宽、4层encoder、1层decoder、4层VAE encoder、FFN3200、8头、32维latent、50步chunk。官方LeRobot核心源码b883328e6c95681ca90a18b102e4ae5e1f91e2bf中的计算类原样使用，剥离无关安装/服务包装；严格加载核对，不宣称与原训练分支逐位等价。

机器人为官方MuJoCo Menagerie xArm7，提交370c43965323c0944b433b202aac5058b5f907a9，完整原网格和惯性/驱动参数。MuJoCo3.3.7、20Hz控制、25个0.002s物理子步。三块10cm立方障碍固定在工作空间的随机3D位置和yaw上，至少一块阻断直接关节插值。是避障到达任务，不是抓取任务；夹爪保持打开。成功需目标点误差<=2.5cm、关节速度范数<.18rad/s持续10步，整回合零障碍/自碰；任何真实碰撞均失败。最长240控制步。动作是7关节绝对执行器目标，统一每步限幅.06rad，无真值规划回退。

演员仅读取当前128px双RGB、自己的7关节位置与速度、用户命令的目标XYZ；障碍真值和专家路径只允许用于教师与诊断。预训练前/腕相机迁移为仿真固定前/侧相机。图像归一化沿用原检查点；状态/动作归一化仅拟合base_train，微调和最终评测固定复用。所有未来padding屏蔽L1与VAE key attention，连续动作块来自同一实际执行轨迹，禁止拼反事实分支。

先采96个无障碍训练布局及16个验证布局，用迁移权重适配7关节控制3000更新；再采160个三方块避障训练布局及32个验证布局，微调6000更新。教师为固定预算RRT-Connect、3cm净距、.015rad轨迹采样，必须实际仿真执行成功且全程无碰撞才纳入；所有拒绝尝试保留，预算不足停止、不降低门槛。源布局候选分组：1100000系列base_train，1110000系列base_val，1200000系列obstacle_train，1210000系列obstacle_val，彼此不重叠。每条布局分组不跨集，未来重复动作损失屏蔽。

两阶段batch16，seed42，FP32、无AMP/TF32；AdamW、wd1e-4、梯度范数1，100步warmup后cosine至10%学习率。基础共享参数lr1e-5，新接口lr1e-4；微调全部lr1e-5。L1+10KL。每500步在每条验证父轨迹4个固定时间窗计算prior masked L1并严格改善选模，step0父模型也参与。模型若未改善如实保留父模型，不把训练完成称为性能提升。训练预算不同是对照局限，不把全部效果归因于避障数据本身。

两个模型和控制器全部冻结后才解封1300000–1300049，共50个新独立布局。每个模型使用相同布局、初始物理状态和初始RGB，最多100个实际回合；如微调选中step0，逐张量内容SHA相等后声明alias并共享同次原始结果，不视作两份独立策略。不能基于最终结果调参、重跑替换失败或更换模型。

报告成功/碰撞率Wilson95%，其他均值及配对差值以布局bootstrap10000次、seed20261116；单训练种子，仅探索性。记录目标误差、碰撞、每步采样净距、路径长度、关节目标总变化、步数和推理耗时。所有失败及固定前5布局的视频从同次真实RGB导出，不能重跑仿真补视频。

预检种子1999000–1999002不进入训练/验证/最终组。物理预检发现的正margin薄盒虚假接触已改为零margin真实接触加mj_geomDistance独立净距核对，并刷新积分后的几何位置；保持真实碰撞零阈值。原失败源码与日志在artifacts/preflight_revision0，不视为当前故障。模型接口验证有限梯度、零优化器更新、未来padding不影响输出、拒绝障碍真值输入。

来源：[用户检查点](https://huggingface.co/shashuo0104/act-pusht)、[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/ufactory_xarm7)、[LeRobot ACT](https://github.com/huggingface/lerobot/tree/v0.3.3/src/lerobot/policies/act)。上游许可证随vendor保存。只有status=complete且artifacts/final_summary.json存在，才称本轮全部完成。
