"""Read-only continuation monitoring; only snapshot/statistics/report writes."""
import contextlib
import io
import re
import numpy as np
from dp_common import ROOT,read,save
import monitor_round4


def get(path):
    p=ROOT/path
    return read(p) if p.exists() else None


def paired(d1,d3):
    seeds=read(ROOT/'artifacts/protocol.json')['development_seeds'];a=[];b=[]
    for s in seeds:
        x=get(f'outputs/D1/development/epoch_{d1["epoch"]:04d}/seed_{s}.json')
        y=get(f'outputs/D3/development/epoch_{d3["epoch"]:04d}/seed_{s}.json')
        assert x['initial_state']==y['initial_state']
        a.append(x['summary']);b.append(y['summary'])
    rng=np.random.default_rng(20261106);rows=[]
    for metric in ['success','max_coverage','final_coverage','pusher_direction_reversals',
                   'action_total_variation_px','coverage_cumulative_decline','block_angular_velocity_total_variation_rad_s']:
        delta=np.asarray([y[metric]-x[metric] for x,y in zip(a,b)])
        boot=delta[rng.integers(0,len(seeds),(2000,len(seeds)))].mean(1)
        rows.append(dict(metric=metric,difference_D3_minus_D1=float(delta.mean()),ci95=np.quantile(boot,[.025,.975]).tolist()))
    return dict(cohort='840000 development only; best checkpoints selected on this cohort',n=20,
        initial_states_identical=True,differences=rows,single_seed_exploratory=True,
        caveat='D3 also masks padded loss; not an isolated representation-only causal comparison',final_test_used=False)


def main():
    with contextlib.redirect_stdout(io.StringIO()):monitor_round4.main()
    snap=get('artifacts/latest_snapshot.json')
    snap['geometry_protocol']=get('artifacts/geometry_protocol.json')
    snap['geometry_interface_audit']=get('artifacts/geometry_interface_audit.json')
    snap['geometry_diffusion_interface_audit']=get('artifacts/D3_diffusion_interface_audit.json')
    snap['geometry_decision']=get('artifacts/geometry_decision.json')
    snap['geometry_feature_progress']=get('geometry/feature_progress.json')
    snap['geometry_training']={}
    for label in ['D3_keypoint_cnn_s42','D3_predicted_keypoint_dp_s42']:
        snap['geometry_training'][label]={k:get(f'runs/{label}/{k}.json') for k in ['progress','validation','best_validation','train_complete']}
    folders=sorted((ROOT/'outputs/D3/development').glob('*/progress.json'))
    snap['D3_evaluation_progress']=dict(path=str(folders[-1]),**read(folders[-1])) if folders else None
    best1=get('runs/D1_rgb_cnn_s42/best_validation.json');best3=get('runs/D3_predicted_keypoint_dp_s42/best_validation.json')
    if best1 and best3:save(ROOT/'artifacts/geometry_development_comparison.json',paired(best1,best3))
    save(ROOT/'artifacts/latest_snapshot.json',snap)
    text=(ROOT/'REPORT.md').read_text()
    complete=snap['training_complete'];p=get('runs/D1_rgb_cnn_s42/progress.json')
    if complete and p:
        text=text.replace(f"步数{p['step']}/{p['total_steps']}",f"已完成步数{complete['steps']}/{complete['total_steps']}（末次周期性损失记录在{p['step']}步）")
    lines=['','## 已注册的 Predicted-Keypoint 几何先导','',
        'D1已完成并通过门槛，选中的epoch500权重冻结；本阶段只训练一个视觉关键点估计器，再冻结它训练一个时间U-Net Diffusion，不做配置网格。',
        '164训练/21验证/21封存测试划分不变；演员输入只有RGB[t-1,t]及推动器位置，经CNN得到预测关键点。真值关键点/位姿/速度只作标签或诊断。',
        '定位门槛：验证集关键点平均误差≤8世界像素、P95≤20世界像素，未通过不训练D3 Diffusion。',
        'D3屏蔽未来填充及起点前重复动作的损失；D1保持原官方损失。因此该比较还包含损失掩码差异，不能把全部差异归于几何表示。',
        f"接口审计：{(snap['geometry_interface_audit'] or {}).get('status','pending')}；D3 Diffusion接口：{(snap['geometry_diffusion_interface_audit'] or {}).get('status','pending')}。"]
    for label,t in snap['geometry_training'].items():
        lines.extend(['',f'### {label}'])
        p=t['progress'];v=t['validation'];b=t['best_validation']
        if p:lines.append(f"{p['step']}/{p['total_steps']}步，epoch{p['epoch']}/{p['total_epochs']}；最新损失{p['loss']:.7g}。")
        else:lines.append('尚未开始。')
        if v and 'mean_world_px' in v:
            lines.append(f"最近验证平均定位误差{v['mean_world_px']:.3f}px，P95 {v['p95_world_px']:.3f}px；最佳平均误差{b['mean_world_px']:.3f}px。")
        elif v:lines.append(f"最近开发成功率{v['success']:.1%}、平均最大覆盖率{v['max_coverage']:.4f}；历史最佳{b['max_coverage']:.4f}。")
    lines.extend(['','Near-Goal恢复采集、D1C/D2混合微调未在本阶段启动；910000最终测试继续封存。',
                  '配置、源码清单、接口审计在artifacts/geometry_*；关键点标注叠图在geometry/label_alignment.png。'])
    (ROOT/'REPORT.md').write_text(text+'\n'.join(lines)+'\n')
    print(__import__('json').dumps(dict(checked_beijing=snap['checked_beijing'],status=snap['status'],active=snap['active'],
        gpus=snap['gpus'],geometry_training=snap['geometry_training'],D3_evaluation_progress=snap['D3_evaluation_progress'],
        interface_status=(snap['geometry_interface_audit'] or {}).get('status'),
        diffusion_interface_status=(snap['geometry_diffusion_interface_audit'] or {}).get('status')),ensure_ascii=False))


if __name__=='__main__':main()
