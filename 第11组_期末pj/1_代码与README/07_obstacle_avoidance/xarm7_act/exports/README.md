# 导出模型

本目录是在选中模型冻结后派生的部署文件，不改变训练、选模或独立评测结果。

`base/model.safetensors`和`finetune/model.safetensors`供本实验的`actor.Actor`加载。它们包含全部7关节模型张量及新状态/动作归一化缓冲；不是原始二维PushT策略的直接替代文件。配置和输入顺序见各自config.json。原始用户检查点保留在vendor/act-pusht，不覆盖。

在服务器实验根目录运行`.venv/bin/python exports/infer_example.py --label finetune`，使用同目录input_example.npz里的训练样例做CPU推理检查；不执行机器人动作。输出50×7个关节目标，仿真控制只执行前5步再重新观察，每个20Hz控制步按已注册关节限位及.06rad目标增量限制。

部署导出必须经过逐张量完全一致及CPU推理往返<=1e-6rad检查。审计与SHA见artifacts/deployment_export_manifest.json。图像为RGB uint8，输入Actor后才除255并按嵌入均值/标准差归一化，勿预先重复归一化。

净距指标按20Hz控制步记录，超过5cm按5cm截断；碰撞则在每个0.002s物理子步检测。这是仿真评测模型，不代表已完成实机验证。
