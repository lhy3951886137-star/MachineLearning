"""Render the latest observed progress without claiming project completion."""
from pathlib import Path
import json

root=Path(__file__).resolve().parent
snapshot=json.loads((root.parent/'server_snapshot/maniskill_latest.json').read_text(encoding='utf-8-sig'))
p=snapshot['training']['ppo']['progress'];last=snapshot['training']['ppo']['validation'];best=snapshot['training']['ppo']['best_validation']
lines=['# 当前执行进度','',f'北京时间：{snapshot["observed_beijing"]}。阶段：{snapshot["stage"]}，状态：{snapshot["status"]}。',
    '',f'已真实完成训练任务：{len(snapshot["completed_training"])}/5；当前仅物理GPU2执行PPO。累计环境步 {p["environment_steps"]:,}/{p["target_environment_steps"]:,}，优化器更新 {p["optimizer_updates"]:,}。',
    '',f'最近40回合开发评估：步数{last["step"]:,}，成功率{last["success"]:.1%}，碰撞率{last["collision"]:.1%}，平均最大覆盖率{last["maximum_coverage"]:.6f}，平均终态覆盖率{last["terminal_coverage"]:.6f}。' if last else '尚无训练后开发评估。',
    '',f'当前选中最佳是step{best["step"]}：成功率{best["success"]:.1%}，平均最大覆盖率{best["maximum_coverage"]:.6f}。step0表示原官方PPO权重，没有避障训练收益；当前结果不能称已提升。',
    '',f'源码/协议冻结核验：{snapshot["freeze_audit"]["status"]}。当前日志错误：{[e for log in snapshot["logs"] for e in log["current_error_lines"]]}。',
    '', '原任务无障碍接入参考：100回合曾达成功93%、末态成功72%。不是本次三障碍独立测试。三方块修复后的未训练开发基线为40回合62.5%。',
    '', '验证张量模式和物理重置缓存问题已修复；两次40回合重复验证一致，ACT与PPO初始物理/RGB一致，40步真实命令重放误差0。原失败尝试额外消耗2,097,152环境步，源码和日志保存在artifacts/implementation_revision0。原学习预算、奖励和门槛未改。',
    '', '后续按已注册顺序：合格教师示范→两种状态ACT各15,000更新→连续失败纠正示范→两者各5,000微调更新→所有权重冻结→共同100独立布局评测。质量门槛失败则保留证据并停止，不以不合格轨迹训练。',
    '', 'ACT_official表示官方状态ACT计算结构随机初始化；ACT_transfer只迁移用户非官方ACT中兼容的Transformer/CVAE，43维状态和3维动作接口重新建立。两者的数据、架构、预算和选模相同。旧xArm7到达成功率不参与直接比较。',
    '', '最终独立布局2390000–2390099仍封存。未生成最终结论；仅status=complete且artifacts/final_summary.json存在才完成全流程。',
    '', '详情见README.md；全部协议、源码清单、接口审计和修复证据已同步本地，并经逐文件SHA核验。']
(root/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(lines[2],lines[4])
