"""Read-only matched-continuation monitoring, extending existing stage reports."""
import contextlib
import io
import json
from dp_common import ROOT, read, save
import monitor_recovery


def get(name):
    path=ROOT/name;return read(path) if path.exists() else None


def main():
    with contextlib.redirect_stdout(io.StringIO()):monitor_recovery.main()
    s=get('artifacts/latest_snapshot.json');protocol=get('artifacts/finetune_protocol.json')
    stage=dict(protocol=protocol,interface_audit=get('artifacts/finetune_interface_audit.json'),
        decision=get('artifacts/finetune_decision.json'),paired_development=get('artifacts/finetune_development_comparison.json'),training={})
    for arm,label in protocol['configuration']['labels'].items():
        item={k:get(f'runs/{label}/{k}.json') for k in ['progress','validation','best_validation','train_complete','sampling_audit']}
        paths=sorted((ROOT/'outputs'/arm/'development').glob('*/progress.json'))
        item['evaluation_progress']=dict(path=str(paths[-1]),**read(paths[-1])) if paths else None
        stage['training'][arm]=dict(label=label,**item)
    try:
        from finetune_model import ensure_finetune
        ensure_finetune();stage['source_and_data_manifest_check']='unchanged'
    except Exception as exc:stage['source_and_data_manifest_check']=repr(exc)
    s['finetune']=stage;save(ROOT/'artifacts/latest_snapshot.json',s)
    lines=['','## 当前等预算D1C/D2继续训练','',
        '连续恢复数据通过原冻结质量门槛。D1C与D2从同一D1 epoch500权重出发，各10000更新、batch64、lr1e-5；先D1C后D2，同时最多一个训练任务。',
        'D1C仅原164条；D2每批32原数据加32成功恢复窗口，父轨迹平衡；两者每更新的共同前32条原始样本相同。',
        '两者使用相同的每序列有效动作掩码损失，冻结D1归一化、K16/H8/DDPM100及两帧RGB/推动器输入；921000质量父回合不训练。',
        '开发选模含父检查点step0候选，若最佳仍为step0会明确标记；不能将复用父结果当成微调后新评估。',
        f"状态：{s['status']['status']} / {s['status']['stage']}；接口审计：{(stage['interface_audit'] or {}).get('status','pending')}。"]
    for arm,item in stage['training'].items():
        p=item['progress'];v=item['validation'];b=item['best_validation']
        lines.append(f"{arm}："+(f"{p['step']}/{p['total_steps']}更新，masked noise MSE={p['loss']:.7g}。" if p else '尚未开始。'))
        if v:lines.append(f"最近开发step{v['step']}：成功率{v['success']:.1%}，平均最大覆盖率{v['max_coverage']:.4f}；最佳step{b['step']}覆盖率{b['max_coverage']:.4f}；父结果复用={v.get('reused_parent_development',False)}。")
    lines.extend(['','多候选评分仍为后续条件阶段；910000最终测试继续封存。协议与数据/源码SHA清单在artifacts/finetune_*。'])
    with (ROOT/'REPORT.md').open('a') as stream:stream.write('\n'.join(lines)+'\n')
    print(json.dumps(dict(checked_beijing=s['checked_beijing'],status=s['status'],active=s['active'],gpus=s['gpus'],finetune=stage),ensure_ascii=False))


if __name__=='__main__':main()
