"""Local sequential collection -> state ACT -> gated vision ACT."""
import json,os,sys,time,traceback,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('NUMBA_CACHE_DIR',str(ROOT/'.numba-cache'))
os.environ.setdefault('TORCH_HOME',str(ROOT/'.torch-cache'))
os.environ.setdefault('PYTHONUTF8','1')

def status(stage,**values):
    row=dict(stage=stage,pid=os.getpid(),local_time=time.strftime('%Y-%m-%d %H:%M:%S'),**values)
    tmp=ROOT/'pipeline_status.tmp';tmp.write_text(json.dumps(row,indent=2),encoding='utf-8');tmp.replace(ROOT/'pipeline_status.json')
    print(json.dumps(row),flush=True)

if __name__=='__main__':
    try:
        collector=None
        if not (ROOT/'data/complete.json').exists():
            collection_log=(ROOT/'collection.log').open('a',buffering=1)
            collection_errors=(ROOT/'collection.stderr.log').open('a',buffering=1)
            collector=subprocess.Popen([sys.executable,'-u','collect.py','--count','100','--images'],cwd=ROOT,stdout=collection_log,stderr=collection_errors)
        status('collecting',target_episodes=100,collector_pid=collector.pid if collector else None)
        while len(list((ROOT/'data').glob('episode_*.npz')))<20:
            if (ROOT/'STOP_REQUESTED').exists():
                if collector:collector.wait()
                status('stopped');sys.exit(0)
            if collector and collector.poll() is not None:raise RuntimeError('Collection exited before pilot data was ready; inspect collection.stderr.log')
            time.sleep(5)
        from train_local import train
        if not (ROOT/'runs/state_pilot/complete.json').exists():
            status('training_state_pilot',collector_pid=collector.pid if collector else None)
            train(vision=False,steps=3000,batch=32,eval_every=1000,run_name='state_pilot',data_limit=20,eval_episodes=5)
        status('collecting_remaining',target_episodes=100,collector_pid=collector.pid if collector else None)
        if collector and collector.wait()!=0:raise RuntimeError('Collection failed; inspect collection.stderr.log')
        if (ROOT/'STOP_REQUESTED').exists():
            status('stopped');sys.exit(0)
        status('training_state')
        train(vision=False,steps=30000,batch=32,eval_every=3000)
        if (ROOT/'STOP_REQUESTED').exists():
            status('stopped');sys.exit(0)
        summary=json.loads((ROOT/'runs/state_act/complete.json').read_text())
        if summary['best_validation_success']<.85:
            status('state_gate_not_met',required=.85,observed=summary['best_validation_success']);sys.exit(0)
        status('training_vision')
        train(vision=True,steps=50000,batch=16,eval_every=5000)
        status('complete' if not (ROOT/'STOP_REQUESTED').exists() else 'stopped')
    except BaseException as e:
        if isinstance(e,SystemExit):raise
        status('failed',error=repr(e));traceback.print_exc();sys.exit(1)
