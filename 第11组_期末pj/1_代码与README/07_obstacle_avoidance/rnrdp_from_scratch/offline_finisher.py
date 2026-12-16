"""Detached, one-shot continuation: audit/package after the existing pipeline ends."""
from pathlib import Path
import datetime
try:
    import fcntl
except ImportError:
    fcntl = None
import json
import os
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
PYTHON=sys.executable


def save(name,value):
    path=ROOT/name;temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');temp.replace(path)


def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()


def main():
    # This lock belongs only to this one-shot postprocessing continuation.
    with (ROOT/'offline_finisher.lock').open('a') as lock:
        if fcntl is not None:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pipeline=json.loads((ROOT/'pipeline_process.json').read_text())
        save('background_workflow_status.json',{'status':'waiting_for_existing_training_and_test',
            'pipeline_pid':pipeline['pid'],'finisher_pid':os.getpid(),'started_beijing':now(),
            'network_required':False,'training_restarted':False})
        while not (ROOT/'pipeline_complete.json').exists():
            if (ROOT/'pipeline_failed.json').exists():raise RuntimeError((ROOT/'pipeline_failed.json').read_text())
            proc=Path(f'/proc/{pipeline["pid"]}')
            if not proc.exists() or (proc/'stat').read_text().split()[2]=='Z':
                raise RuntimeError('Existing pipeline exited without a completion record; inspect its saved logs/checkpoints')
            time.sleep(15)
        assert json.loads((ROOT/'results/summary.json').read_text())['status']=='complete'
        environment=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='offline')
        save('background_workflow_status.json',{'status':'auditing_and_packaging','started_beijing':now(),
            'network_required':False,'training_restarted':False})
        if not (ROOT/'delivery_receipt.json').exists():
            with (ROOT/'logs/final_audit.log').open('w') as output:
                subprocess.run([PYTHON,str(ROOT/'finish_report.py')],cwd=ROOT,env=environment,
                    stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,check=True)
        receipt=json.loads((ROOT/'delivery_receipt.json').read_text())
        assert receipt['audit']['status']=='PASS'
        save('background_workflow_status.json',{'status':'complete','finished_beijing':now(),
            'network_required':False,'training_restarted':False,'delivery':receipt['path'],
            'delivery_sha256':receipt['sha256'],'result':receipt['result']})
        print('Offline training/test/report workflow complete',flush=True)


if __name__=='__main__':
    try:main()
    except Exception as error:
        save('background_workflow_failed.json',{'status':'failed','error':str(error),'time_beijing':now()})
        raise
