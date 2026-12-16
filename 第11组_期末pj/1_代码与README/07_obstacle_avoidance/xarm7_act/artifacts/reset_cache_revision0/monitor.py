"""Read-only progress snapshot for the isolated GPU2 pipeline."""
import json,subprocess
from common import ROOT,read,save,beijing


def optional(name):
    p=ROOT/name;return read(p) if p.exists() else None


def main():
    import psutil
    s=optional('artifacts/status.json');out=dict(checked_beijing=beijing(),status=s,collection=optional('artifacts/collection_progress.json'),training={},evaluation={})
    for label in ['base','finetune']:
        out['training'][label]={k:optional(f'runs/{label}/{k}.json') for k in ['progress','validation','best_validation','train_complete']}
        out['evaluation'][label]={k:optional(f'evaluation/{label}/{k}.json') for k in ['progress','summary','complete']}
    out['processes']=[]
    if s:
        candidates=[dict(pid=s.get('pid'),task='coordinator')]
        if s.get('running'):candidates.append(s['running'])
        for item in candidates:
            try:p=psutil.Process(item['pid']);out['processes'].append(dict(**item,status=p.status(),cpu_seconds=sum(p.cpu_times()[:2])))
            except (psutil.NoSuchProcess,TypeError):out['processes'].append(dict(**item,status='not_running'))
    out['gpu2']=subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=uuid,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
    out['final_summary']=optional('artifacts/final_summary.json');out['video_progress']=optional('artifacts/video_progress.json')
    save(ROOT/'artifacts/latest_snapshot.json',out);print(json.dumps(out,ensure_ascii=False))


if __name__=='__main__':main()
