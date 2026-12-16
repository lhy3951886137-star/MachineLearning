"""Resume-safe Stage 2: array export -> preflight -> vision training -> confirmation."""
import datetime,hashlib,os,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('NUMBA_CACHE_DIR',str(ROOT/'.numba-cache'))
os.environ.setdefault('TORCH_HOME',str(ROOT/'.torch-cache'))
os.environ.setdefault('PYTHONUTF8','1')
from vision_io import S2,save_json,read_json,stopped

def status(stage,**fields):
    value=dict(stage=stage,pid=os.getpid(),local_time=datetime.datetime.now().isoformat(),**fields)
    save_json(S2/'pipeline_status.json',value);save_json(ROOT/'pipeline_status.json',dict(phase='stage2_vision',**value));print(value,flush=True)

def job(name,script,marker,progress):
    if (S2/marker).exists():return
    for attempt in range(1,4):
        stopped()
        flags=(subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP) if os.name=='nt' else 0
        with (S2/f'{name}.log').open('a',encoding='utf-8',buffering=1) as stdout,(S2/f'{name}.stderr.log').open('a',encoding='utf-8',buffering=1) as stderr:
            process=subprocess.Popen([sys.executable,'-X','faulthandler','-u',script],cwd=ROOT,stdout=stdout,stderr=stderr,creationflags=flags)
        while process.poll() is None:
            # Workers observe STOP_REQUESTED and checkpoint/close themselves.
            try:value=read_json(S2/progress)
            except (OSError,ValueError):value={}
            save_json(S2/'supervisor_status.json',dict(status='running',job=name,supervisor_pid=os.getpid(),launcher_pid=process.pid,worker_pid=value.get('pid'),attempt=attempt,progress=value,local_time=datetime.datetime.now().isoformat()))
            time.sleep(5)
        code=process.returncode
        with (S2/'events.jsonl').open('a') as f:f.write(__import__('json').dumps(dict(job=name,attempt=attempt,exit_code=code,time=datetime.datetime.now().isoformat()))+'\n')
        stopped()
        if code==0 and (S2/marker).exists():return
        if code==1 or attempt==3:raise RuntimeError(f'{name} exited {code}; inspect stage2/{name}.stderr.log')
        status('retrying_native_exit',job=name,attempt=attempt,exit_code=code)

def main():
    S2.mkdir(exist_ok=True)
    from vision_prepare import prepare
    prepare();stopped()
    protocol=dict(stage=2,demos=150,original_replays=100,new_expert_demos=50,physics='frozen precision_env.py',steps=100000,observation='robot XY + two RGB histories only',execution_steps=4,development_seeds=list(range(10100000,10100050)),confirmation_seeds=list(range(10200000,10200050)),success_coverage=.95,required_success=.85,stage3_auto_start=False)
    save_json(S2/'protocol.json',protocol)
    status('exporting_and_collecting_visual_demonstrations')
    job('data','vision_data.py','data/complete.json','data/status.json')
    status('checking_visual_model')
    job('preflight','vision_smoke.py','preflight.json','preflight.json')
    if not read_json(S2/'preflight.json')['passed']:raise RuntimeError('Visual preflight did not pass')
    status('training_vision_diffusion')
    job('training','vision_train.py','runs/vision_diffusion/complete.json','runs/vision_diffusion/status.json')
    status('confirming_frozen_vision')
    job('confirmation','vision_runtime.py','vision_gate.json','confirmation/progress.json')
    gate=read_json(S2/'vision_gate.json')
    status('ready_for_stage3' if gate['passed'] else 'vision_gate_not_met',confirmation_success=gate['confirmation']['success_rate'],stage3_started=False)
    save_json(S2/'supervisor_status.json',dict(status='finished',pid=os.getpid(),passed=gate['passed']))

if __name__=='__main__':
    try:main()
    except InterruptedError:status('stopped');save_json(S2/'supervisor_status.json',dict(status='stopped',pid=os.getpid()))
    except BaseException as e:
        status('failed',error=repr(e));save_json(S2/'supervisor_status.json',dict(status='failed',pid=os.getpid(),error=repr(e)));traceback.print_exc();sys.exit(1)
