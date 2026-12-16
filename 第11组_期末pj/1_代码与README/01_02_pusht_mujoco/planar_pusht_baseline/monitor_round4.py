"""Read-only experiment inspection; writes its own snapshot and derived report."""
import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import time
ROOT=Path(__file__).resolve().parent


def get(p):
    p=ROOT/p
    return json.loads(p.read_text()) if p.exists() else None


def process(pid):
    try:
        import psutil
        p=psutil.Process(pid)
        return dict(exists=p.is_running() and p.status()!='zombie',status=p.status(),cpu_seconds=sum(p.cpu_times()[:2]),cmdline=p.cmdline())
    except Exception:return dict(exists=False)


def main():
    state=get('artifacts/round4_status.json') or {}
    active=[]
    for gpu,task in state.get('running',{}).items():
        label=task['task'];log=Path(task['log']);text=log.read_text(errors='replace') if log.exists() else ''
        hit=[x[-300:] for x in text.splitlines() if re.search(r'Traceback|CUDA.*(?:error|out of memory)|OutOfMemory|\b(?:nan|inf)\b|non.?finite',x,re.I)]
        active.append(dict(physical_gpu=gpu,**task,process=process(task['pid']),log_age_seconds=round(time.time()-log.stat().st_mtime,1) if log.exists() else None,
            error_lines=hit[-8:],progress=get(f'runs/{label}/progress.json'),validation=get(f'runs/{label}/validation.json'),
            evaluation_progress=get(f'outputs/{label.split("_")[0]}/acceptance/progress.json')))
    gpu=subprocess.run(['nvidia-smi','--id=4,7','--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True)
    snapshot=dict(checked_beijing=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),status=state,
         coordinator_process=process(state.get('pid',0)),bootstrap=get('artifacts/bootstrap_status.json'),download=get('artifacts/download_progress.json'),
         active=active,gpus=gpu.stdout.strip(),gpu_query_error=gpu.stderr.strip(),interface_audit=get('artifacts/interface_audit.json'),
         stage0_decision=get('artifacts/stage0_decision.json'),stage1_decision=get('artifacts/stage1_decision.json'),
         near_goal=get('near_goal/quality_report.json'),training_complete=get('runs/D1_rgb_cnn_s42/train_complete.json'),
         final_summary_exists=(ROOT/'artifacts/final_summary.json').exists())
    p=ROOT/'artifacts/latest_snapshot.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(snapshot,indent=2,ensure_ascii=False));tmp.replace(p)
    subprocess.run([os.sys.executable,str(ROOT/'report_round4.py')],check=True)
    print(json.dumps(snapshot,indent=2,ensure_ascii=False))


if __name__=='__main__':main()
