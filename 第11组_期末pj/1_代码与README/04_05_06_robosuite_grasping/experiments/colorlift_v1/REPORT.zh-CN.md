# ColorLift：HSV 与三种 ACT 输入结构对照

## 环境与成功定义

robosuite 环境名为 `ColorLift` / `colorlift`，使用 Panda、OSC_POSE、红黄蓝三个4cm/64g刚体。每回合三块均随机平移、随机yaw，并打乱采样颜色顺序；中心距离至少95mm，另用保守圆形包围界检查不重叠。

默认目标是红色。高度以本回合该物块初始中心高度为基准，**抬升量严格大于0.04m**，并有正确双指抓取接触；在目标线速度≤0.025m/s、角速度≤0.4rad/s、相对保持起点漂移≤5mm的条件下，连续保持2s。20Hz计时需40个有效控制步；接触允许最多2步检测抖动宽限。保持条件失效后计时清零。

抓错颜色即失败。目标指尖抓取和物块静置桌面接触属于预期接触；机器人碰桌面/干扰块、非指尖碰目标、自碰撞及物块互碰分别记录。机器人相关阈值5N、物块互碰1N，按500Hz物理子步检测；碰撞作为独立指标，另外报告无碰撞成功率。

本次模型编译的body ID：`{'red': 25, 'yellow': 26, 'blue': 27}`。环境提供 `color_body_ids`，每次模型重建都会刷新；每回合元数据保存ID、body名称与初始位置。

RGB 与机器人本体观测来自 robosuite；策略只接收双相机图像/HSV掩码、关节与夹爪位置、末端XYZ、当前阶段和目标颜色one-hot。物体真值位置、body ID、速度和距离仅用于测评日志，不输入ACT或驱动执行器。

## HSV 与四分动作

HSV由RGB图像用 OpenCV RGB2HSV + inRange 得到；红色采用跨Hue零点的两个区间，黄色、蓝色各一个区间，随后3×3开运算和小区域过滤。掩码三通道固定对应红/黄/蓝，不是渲染器真值分割。环境验证时与渲染几何体分割的IoU约0.93–0.99，真值只用于验证。

动作顺序为：接近目标 → 精确对准 → 夹紧 → 抬升并保持。ACT预测XYZ与阶段建议；共同执行器按机器人自身到位、夹爪稳定和最小闭合时间推进，限制跳阶段和倒退，冻结夹紧后的XY并在抬升到位后锁定保持目标。XYZ、速度限幅、死区和阶段推进均不读取目标物体真值。

`macro_actions`记录实际阶段进入数；`control_steps`记录所有底层控制步。2s保持所需的40步单列，不计入有效保持期间的空等。检测到空夹爪持续12步时提前结束。四个宏动作不会把真实物理耗时伪装成4步。

开发阶段曾发现纯阶段建议等待造成对准停滞，随后在开发初态上修正为上述共同完成驱动规则；正式测试初态未用于该调整。记录见 `rgb/eval_dev/` 与 `protocol.json` 的控制器版本。

## 公平对照配置

| 结构 | 每相机输入 | 其他设置 |
| --- | --- | --- |
| RGB-ACT | RGB 3通道 | 共享ResNet18与ACT Transformer/CVAE |
| Mask-ACT | 红/黄/蓝二值HSV 3通道 | 同一骨干与模型规模 |
| RGB+Mask-ACT | RGB+HSV共6通道，早期融合 | 扩展第一卷积；RGB权重保留、额外Mask权重零初始化 |

三组共用100条训练示范、20条独立验证示范，训练各8000次更新，batch32、seed42、chunk16，每3个控制步重新查询。网络17.66M参数量级；融合仅增加9408个第一层卷积参数。ResNet18为ImageNet初值，hidden256、encoder2层、decoder3层。损失为XYZ L1 + 0.25阶段交叉熵 + 10×KL。按独立验证集prior重建误差选择检查点。

示范由HSV掩码、相机标定与四阶段OSC专家采集，不使用物体真值位置控制。采集保存120条成功示范，另记录0次未成功尝试。HSV+OSC基线单独在同一批30个新初态上评测，未筛选成功回合。

正式测试seed为40000–40029；四组的三个物块初始位置逐回合完全一致。仅使用物理GPU0、1训练，最多两张；各模型一次训练随机种子，成功率同时给出Wilson区间，不能作多种子统计显著性的结论。

## 实测结果

| 结构 | 成功/30 | 成功率 | 成功平均控制步 | 扣除必要40步后 | 抓错颜色率 | 碰撞回合率 | 最终保持失败率 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HSV+OSC | 30/30 | 100.0% | 95.6 | 55.6 | 0.0% | 0.0% | 0.0% |
| RGB-ACT | 27/30 | 90.0% | 101.3 | 61.3 | 0.0% | 0.0% | 0.0% |
| Mask-ACT | 29/30 | 96.7% | 96.8 | 56.8 | 0.0% | 0.0% | 0.0% |
| RGB+Mask-ACT | 28/30 | 93.3% | 98.9 | 58.9 | 0.0% | 0.0% | 3.3% |

成功回合集合可能不同，不能仅以成功平均步数判断算法快慢；失败提前结束也不能算作成功效率提升。完整无碰撞成功率、保持中断率和每个初态结果见CSV/JSON。

![对照](comparison.png)

## 无效动作诊断

| 结构 | 阶段内命令反转/回合 | 阶段内末端反转/回合 | 闭合后空等步/回合 | 空夹爪空等步/回合 | 距离停滞步/回合 |
| --- | --- | --- | --- | --- | --- |
| HSV+OSC | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 |
| RGB-ACT | 0.00 | 0.17 | 0.90 | 0.00 | 6.00 |
| Mask-ACT | 0.00 | 0.10 | 0.97 | 0.00 | 0.07 |
| RGB+Mask-ACT | 0.00 | 0.07 | 1.90 | 0.27 | 1.23 |

![诊断](diagnostics.png)

精确定义及阈值见 `metric_dictionary.zh-CN.json`；阶段内反转排除下降转抬升等阶段切换。距离停滞只统计接近/对准，避免把夹紧或必要保持误判成不进步。末端到目标距离使用真值测量，仅作日志。

## 案例与文件

- HSV+OSC：seed 40000，`success`，91步；[视频](hsv/eval_test/episode_000.mp4)、[逐步CSV](hsv/eval_test/episode_000_steps.csv)。
- RGB-ACT：seed 40000，`success`，92步；[视频](rgb/eval_test/episode_000.mp4)、[逐步CSV](rgb/eval_test/episode_000_steps.csv)。
- RGB-ACT：seed 40004，`empty_grasp`，72步；[视频](rgb/eval_test/episode_004.mp4)、[逐步CSV](rgb/eval_test/episode_004_steps.csv)。
- Mask-ACT：seed 40000，`success`，98步；[视频](mask/eval_test/episode_000.mp4)、[逐步CSV](mask/eval_test/episode_000_steps.csv)。
- Mask-ACT：seed 40003，`empty_grasp`，73步；[视频](mask/eval_test/episode_003.mp4)、[逐步CSV](mask/eval_test/episode_003_steps.csv)。
- RGB+Mask-ACT：seed 40000，`success`，90步；[视频](rgb_mask/eval_test/episode_000.mp4)、[逐步CSV](rgb_mask/eval_test/episode_000_steps.csv)。
- RGB+Mask-ACT：seed 40004，`hold_failure`，123步；[视频](rgb_mask/eval_test/episode_004.mp4)、[逐步CSV](rgb_mask/eval_test/episode_004_steps.csv)。

`comparison.csv`为总表；各结构`eval_test/episodes.csv`为逐回合结果，`episode_NNN_steps.csv`包含目标距离、阶段、请求阶段、XYZ命令、夹爪间隙和所有检测标志。`metrics.json`保存任务参数、训练参数、body IDs与每回合初态。`policy.pt`含推理权重、归一化统计、结构和任务配置。

## 超参数试验入口

```bash
source /home/catlab/mujoco_robosuite/activate.sh
export CUDA_VISIBLE_DEVICES=1 MUJOCO_EGL_DEVICE_ID=1
python -m colorlift.train --variant rgb_mask --lr 5e-5 --chunk-size 8 --output experiments/colorlift_v1/tuning/fusion_trial
python -m colorlift.evaluate --variant rgb_mask --checkpoint experiments/colorlift_v1/tuning/fusion_trial/best.pt --split dev --episodes 6 --output experiments/colorlift_v1/tuning/fusion_trial/eval_dev
python -m colorlift.aggregate
```

训练超参数可用CLI调整；OSC增益、限幅、死区、阶段门限、保持和诊断阈值在`config.json`。评测可用`--config`指定修改副本并用`--output`独立保存。改变任务或重新采集时设置新的`COLORLIFT_RUN_DIR`，避免混用旧示范。默认训练与正式对照针对红色目标；环境支持其他目标颜色，需相应颜色示范再训练后评估。

参考：[robosuite控制器](https://robosuite.ai/docs/modules/controllers.html)、[OpenCV HSV](https://docs.opencv.org/4.x/df/d9d/tutorial_py_colorspaces.html)、[官方ACT源码](https://github.com/tonyzhaozh/act)。
