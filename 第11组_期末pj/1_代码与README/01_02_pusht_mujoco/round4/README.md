# 第四轮：专家精度、可控微推与100k Diffusion

本轮由 `start_round4.ps1` 启动，`status.ps1` 查看，`stop.ps1` 请求安全停止。旧数据、旧物理环境与旧权重保留；新环境、新数据和归一化独立版本化。

## 已核实的旧结果

第三轮 Diffusion 已完成20k，最佳开发成功率34%。这仅是该预算和实现下的结果，不是算法能力上限。

100条旧示范在**保存的最后一个动作前观测**中，平均覆盖率93.81%、位置误差2.26mm、角度1.30°；原采集日志记录的**实际执行最后一动作后**为96.09%、1.41mm、0.93°。这两个时刻不同。仅2条满足本轮98%覆盖、1.5mm、1.5°的联合标准。逐条结果见 `audit/original_expert_terminals.json`；后动作统计来源已标明为原始采集日志。

原Run1环境源码与物体XML哈希仍一致，冻结权重在原20种子仍为11/20；统一50种子为22/50。配置差异包括输入表示、学习率日程、执行长度、正则、采样权重和预算。干净几何6k短实验的归一化统计重新拟合后差异为0，目标坐标可从净几何重建，误差低于4e-9m。尚无证据据此认定全局环境被意外改动，或将短实验0%断定为某个已证实的代码Bug。目录没有Git仓库，使用已有冻结源码哈希和完整JSON进行对照，详见 `audit/configuration_diff.json`。

另外核实旧启发式专家写死的质心Y=10.714mm，而MuJoCo实际为19.286mm。新专家直接读取 `body_ipos`；放大后实际质心Y=24.107mm。修正这个启发式不等于已证明全部策略退化均由它引起。

## 物理与新专家

- T块宽/长15cm、厚3cm，总质量仍为0.21kg；目标轮廓同比例放大。
- 原封装有效满幅XY增量为1cm，而非裸OSC默认的5cm。本轮OSC平移输出上限设0.02m，包装层明确有效策略增量0.004m；Z/朝向仍由反馈保持。
- kp=300、damping ratio=1.2，物体和桌面滑动摩擦0.12，物体geom solref=(0.03,1.2)、solimp=(0.9,0.95,0.001)。MuJoCo friction三个分量为滑动、扭转和滚动，不是独立的静/动摩擦两系数。接触实际响应经过测量，不宣称已排除所有姿态下的粘滑。
- 控制接触姿态下5步脉冲：动作0.05/0.1/0.2/0.4对应物体累计运动约0.145/0.352/0.761/1.638mm，最大单步约0.371mm；接触确认和全部逐步数据保存在 `audit/micro_push_response.json`。
- 专家从MuJoCo读取真实质心，选择接触与绕行，使用轻微摩擦力补偿和随误差缩小的微推。判定条件为覆盖率>=98%、中心距离<1.5mm、角度<1.5°，并保持5帧；不满足的尝试拒绝，不能降低门槛凑数。
- 正式重采100条，全程保存实际执行float32动作、动作前状态、覆盖率以及真实终态。前5条逐动作精确重放，误差<=1e-5且终态条件均需通过。新动作尺度、物体尺寸和动力学已变，旧175条标签不混入本轮新数据。

## 两条独立训练线

**旧环境预算对照**：从第三轮 `latest.pt` 的实际20,000步继续到累计100,000步，保留模型、EMA、AdamW动量和RNG。旧MEAN_STD保持原样，下一训练批和在线动作已逐值验证一致。由于原cosine已经降至0，本轮明确新设1,000步warmup与剩余80k的cosine，是新的续训阶段，不冒充原100k计划的逐位连续运行。历史最佳34%仍保存在第三轮，独立报告。

**新精度主训练**：100条采齐后从头训练100,000步。batch64、lr=1e-4、EMA=.995、warmup1000、To=2、Tp=16、Ta=8，训练与评测同一新环境。采用MIN_MAX：位置/误差界限只从训练轨迹拟合，设置10mm最小半范围；sin/cos和动作使用已知[-1,1]物理界限。观测不做静默裁剪。动作归一化与反归一化显式记录，DDIM去噪样本按动作物理界限裁剪。50%概率从coverage>70%的帧抽样，其余均匀抽样，强化精对齐而非只按时间位置猜测。

两线都使用同一独立低维条件Transformer扩散模型和官方diffusers调度器；不是LeRobot U-Net的逐参数复现，也不存在LeRobot输入键分类机制。增加预算是待测实验，不保证必达85%。新数据训练只在真实采齐后开始；旧预算训练与CPU采集可并行，单GPU两项训练依次执行。

每10,000步评测50个场景并保留逐场景结果、物理轨迹与对应权重快照。不会在20k因低成功率提前终止。旧预算对照使用原900000～900049种子；新开发验证用9100000～9100049。主训练结束后同一最佳权重比较执行8步与4步，再冻结模型；开发成功率>=85%才在9200000～9200049新种子上独立确认。成功阈值始终为coverage>=95%，训练示范终止条件更严格。新物体更大、摩擦与控制也变了，旧/新环境分数不能当成仅算法变化的严格单变量对比。

## 进程和产物

`run_round4.py`监督每个子任务，保存退出码并对意外进程退出最多重试两次；普通Python异常明确失败。单条已完成数据和逐场景JSON可断点复用。若采集失败，会先允许不受影响的旧预算对照完成；若旧预算对照失败但精度数据有效，新精度主训练仍可继续。`STOP_REQUESTED`使各任务保存并安全停止。

- `protocol.json` / `source_snapshot/`：冻结方案与源码。
- `verification.json`：旧批次/动作一致性、MIN_MAX数值往返、GPU更新、模型加载和新环境推理预检，不能作为正式性能成绩。
- `precision_data/status.json`、`attempts.jsonl`、`replay_audit.json`、`complete.json`：严格采集及拒绝记录。
- `runs/legacy_diffusion_100k/`、`runs/precision_diffusion_100k/`：两条训练线及每10k评测。
- `supervisor_status.json` / `supervisor_events.jsonl`：主进程、子进程、重试与进度。
- 根目录 `round4_collection*`、`round4_legacy*`、`round4_precision*`、`round4_confirmation*`：各子任务stdout/stderr；`round4_pipeline*`为协调器日志。
- `execution4/`、`frozen_precision_model.json`、`confirmation/`、`state_gate.json`：执行长度对照及独立确认。通过后标记 `ready_for_vision`，本轮不自动声称视觉训练已开始。

参考：[MuJoCo接触与摩擦](https://mujoco.readthedocs.io/en/stable/modeling.html)、[Diffusion Policy归一化实现](https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/model/common/normalizer.py)、[LeRobot官方Push-T配置](https://huggingface.co/lerobot/diffusion_pusht/blob/main/config.json)。后者确实使用STATE/ACTION的MIN_MAX，但其视觉输入和模型结构与本项目不同。
