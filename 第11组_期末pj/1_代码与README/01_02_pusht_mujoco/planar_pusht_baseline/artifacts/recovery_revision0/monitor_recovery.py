"""Read training/collection state; only write derived snapshots and reports."""
import contextlib
import io
import json
import psutil
from dp_common import ROOT, read, save
import monitor_geometry


def get(name):
    path=ROOT/name
    return read(path) if path.exists() else None


def main():
    with contextlib.redirect_stdout(io.StringIO()):monitor_geometry.main()
    snapshot=get('artifacts/latest_snapshot.json')
    recovery={name:get(path) for name,path in dict(
        protocol='artifacts/recovery_protocol.json',interface_audit='artifacts/recovery_interface_audit.json',
        progress='recovery/progress.json',parent_progress='recovery/parent_rollouts/progress.json',
        expert_batch_progress='recovery/expert_batch_progress.json',quality='recovery/quality_report.json',
        collection_complete='recovery/collection_complete.json',decision='artifacts/recovery_data_decision.json').items()}
    workers=[]
    for task in snapshot['active']:
        try:
            for p in psutil.Process(task['pid']).children(recursive=True):
                try:workers.append(dict(pid=p.pid,status=p.status(),cpu_seconds=sum(p.cpu_times()[:2]),cmdline=p.cmdline()))
                except psutil.Error:pass
        except psutil.Error:pass
    recovery['CPU_workers']=workers
    if recovery['protocol']:
        from recovery_data import ensure_recovery
        try:ensure_recovery();recovery['source_manifest_check']='unchanged'
        except Exception as exc:recovery['source_manifest_check']=repr(exc)
    snapshot['recovery']=recovery
    save(ROOT/'artifacts/latest_snapshot.json',snapshot)
    lines=['','## 当前连续专家恢复数据阶段','',
        '几何先导3个训练任务均已完成，D1和D3选中的开发检查点冻结；整轮注册流程尚未完成。',
        '新来源组920000–920079仅训练、921000–921019仅质量验证；与830000接入、840000开发、910000最终测试隔离。',
        '从D1实际执行前缀重放接入，每条恢复分支连续真实执行Oracle MPC动作；真值仅教师标签与诊断，非纯RGB部署结果。',
        '16步动作标签不拼接分支；尾部填充和前专家动作必须屏蔽损失。恢复质量PASS前不训练D1C/D2。',
        f"状态：{snapshot['status']['status']} / {snapshot['status']['stage']}。",
        f"接口审计：{(recovery['interface_audit'] or {}).get('status','pending')}；数据质量：{(recovery['quality'] or {}).get('status','pending')}。"]
    p=recovery['progress']
    if p:lines.append(f"父回合{p['parent_rollouts_completed']}/{p['parent_rollouts_total']}，专家分支{p['expert_branches_completed']}，真实专家动作{p['expert_steps']}；专家beta=1。")
    q=recovery['quality']
    if q:lines.append(f"完整16步训练窗{q['full16_training_windows']}；覆盖率≥.90完整窗{q['full16_coverage_ge90_windows']}；失败门槛{q['failed_gates']}。")
    lines.extend(['','协议与源码清单：artifacts/recovery_protocol.json、recovery_source_manifest.json；质量报告：recovery/quality_report.json。',
                  '后续先另行注册同D1起点、同预算的D1C与1:1混合D2，再串行训练。910000最终测试继续封存。'])
    with (ROOT/'REPORT.md').open('a') as stream:stream.write('\n'.join(lines)+'\n')
    print(json.dumps(dict(checked_beijing=snapshot['checked_beijing'],status=snapshot['status'],active=snapshot['active'],
        gpus=snapshot['gpus'],recovery=recovery,final_summary_exists=snapshot['final_summary_exists']),ensure_ascii=False))


if __name__=='__main__':main()
