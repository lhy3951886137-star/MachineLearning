"""Honor the user's evaluation-only instruction; preserve all training evidence."""
import json
import os
from pathlib import Path
import shutil
import signal
import time
import psutil
from common import ROOT,read,save,sha,now

def gone(p):
    return not p.is_running() or p.status()==psutil.STATUS_ZOMBIE

def wait_for(p,seconds):
    until=time.time()+seconds
    while time.time()<until:
        if gone(p):return True
        time.sleep(.25)
    return gone(p)

def main():
    state=read('artifacts/status.json');before=dict(state)
    coord=state.get('coordinator_pid');worker=state.get('running',{}).get('pid')
    observed=[]
    for pid,expected in [(coord,'run_pipeline.py'),(worker,'train_ppo.py')]:
        if not pid:continue
        try:p=psutil.Process(pid)
        except psutil.NoSuchProcess:continue
        assert p.cwd()==str(ROOT) and expected in p.cmdline(),(pid,p.cmdline())
        observed.append((p,expected))
    # Stop the coordinator first so it cannot launch any later training stage.
    for p,expected in observed:
        if expected=='run_pipeline.py' and not gone(p):
            p.send_signal(signal.SIGTERM);assert wait_for(p,10)
    for p,expected in observed:
        if expected=='train_ppo.py' and not gone(p):
            p.send_signal(signal.SIGINT)
            if not wait_for(p,30):
                p.send_signal(signal.SIGTERM);assert wait_for(p,10)
    for p,_ in observed:assert gone(p)
    archive=ROOT/'artifacts/cancelled_training_registration'
    archive.mkdir(parents=True,exist_ok=True)
    moved={}
    for path in sorted((ROOT/'artifacts').glob('*_registration.json')):
        if path.name.startswith('direct_'):continue
        destination=archive/path.name
        assert not destination.exists(),destination
        moved[path.name]=sha(path);path.rename(destination)
    last=read('runs/ppo/progress.json') if (ROOT/'runs/ppo/progress.json').exists() else None
    save('artifacts/user_evaluation_only_change.json',dict(status='training_stopped',requested='不要微调，直接测评即可',
        stopped_processes=[dict(pid=p.pid,command=name,stopped=True) for p,name in observed],
        before_status=before,last_training_progress=last,archived_registrations=moved,
        archived_training_excluded_from_direct_results=True,no_ACT_training_started=not (ROOT/'runs/ACT_official/progress.json').exists(),
        original_weights_preserved=True,changed_beijing=now()))
    save('artifacts/status.json',dict(status='evaluation_only',stage='direct_evaluation_preparation',physical_gpu=2,running={},
        registered_training=[],completed_training=[],training_cancelled_by_user=True,training_evidence_preserved='runs/ppo',updated_beijing=now()))
    print(json.dumps(dict(training_stopped=True,stopped_pids=[p.pid for p,_ in observed],last_environment_steps=(last or {}).get('environment_steps'),
        archived_training_excluded_from_direct_results=True),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
