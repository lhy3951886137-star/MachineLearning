"""Read-only final-run monitoring and derived report refresh."""
import contextlib
import io
import json
from dp_common import ROOT, read, save
import monitor_finetune


def get(name):
    path=ROOT/name;return read(path) if path.exists() else None


def main():
    with contextlib.redirect_stdout(io.StringIO()):monitor_finetune.main()
    s=get('artifacts/latest_snapshot.json');catalog=get('artifacts/final_model_catalog.json')
    final=dict(protocol=get('artifacts/final_protocol.json'),model_catalog=catalog,
        interface_audit=get('artifacts/final_interface_audit.json'),unseal=get('artifacts/final_test_unseal.json'),
        evaluations={},video_progress=get('final/video_progress.json'),summary=get('artifacts/final_summary.json'))
    for label in catalog['canonical_models']:
        final['evaluations'][label]={k:get(f'outputs/final/{label}/{k}.json') for k in ['progress','complete','summary']}
    try:
        from final_common import ensure_final
        ensure_final(full=True);final['source_and_model_manifest_check']='unchanged'
    except Exception as exc:final['source_and_model_manifest_check']=repr(exc)
    s['final']=final;save(ROOT/'artifacts/latest_snapshot.json',s)
    lines=['','## 最终冻结配对评估','',
        '五个注册训练任务已完成。多候选评分未在本轮开展；选中D1C/D2均回退父D1，按同一权重复用结果，固定10000步末轮另作预注册诊断。',
        '主标签7个、末轮诊断2个，共7个不同策略；每策略910000–910049共50回合，保存同次原始RGB与命令状态。',
        f"当前状态：{s['status']['status']} / {s['status']['stage']}；接口审计：{(final['interface_audit'] or {}).get('status','pending')}；最终测试解封：{final['unseal'] is not None}。"]
    for label,record in final['evaluations'].items():
        p=record['progress'];lines.append(f"{label}：{p['completed'] if p else 0}/50回合；完成标记={record['complete'] is not None}。")
    if final['video_progress']:lines.append(f"视频：{final['video_progress']['completed']}/{final['video_progress']['total']}。")
    lines.extend(['','单训练种子仅探索性；D0外部训练重叠、ACT/DP历史与预算差别、D3损失掩码差异均保留。',
        '最终统计artifacts/final_statistics.json；模型与SHA：artifacts/final_model_catalog.json；同次原始帧outputs/final/；视频final/videos/。'])
    with (ROOT/'REPORT.md').open('a') as stream:stream.write('\n'.join(lines)+'\n')
    if (ROOT/'FINAL_REPORT.md').exists():
        with (ROOT/'REPORT.md').open('a') as stream:stream.write('\n'+(ROOT/'FINAL_REPORT.md').read_text())
    print(json.dumps(dict(checked_beijing=s['checked_beijing'],status=s['status'],active=s['active'],gpus=s['gpus'],final=final),ensure_ascii=False))


if __name__=='__main__':main()
