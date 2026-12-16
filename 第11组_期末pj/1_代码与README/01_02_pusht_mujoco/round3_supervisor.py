"""Operational recovery wrapper; leaves the frozen experiment source unchanged."""
import datetime,json,os,subprocess,sys,time,traceback
from pathlib import Path

ROOT=Path(__file__).resolve().parent
STATUS=ROOT/'round3/supervisor_status.json'
LOG=ROOT/'round3/supervisor_events.jsonl'

def save_status(**values):
    row=dict(supervisor_pid=os.getpid(),local_time=datetime.datetime.now().isoformat(timespec='seconds'),**values)
    STATUS.parent.mkdir(parents=True,exist_ok=True)
    tmp=STATUS.with_suffix('.tmp');tmp.write_text(json.dumps(row,indent=2),encoding='utf-8');tmp.replace(STATUS)
    return row

def event(**values):
    row=save_status(**values)
    with LOG.open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)

def pipeline_status():
    try:return json.loads((ROOT/'round3/pipeline_status.json').read_text())
    except (OSError,ValueError):return {}

def exit_hex(code):return f'0x{code & 0xffffffff:08X}'

def main():
    # Retry at most twice for native/process termination. Ordinary Python
    # exceptions exit with code 1 and require diagnosis, not an endless retry.
    maximum_attempts=3
    for attempt in range(1,maximum_attempts+1):
        if (ROOT/'STOP_REQUESTED').exists():event(status='stopped',reason='stop_requested');return 0
        launch=datetime.datetime.now();previous=pipeline_status().get('pid')
        env=os.environ.copy();env['PYTHONFAULTHANDLER']='1';env['PYTHONUNBUFFERED']='1';env['PYTHONUTF8']='1'
        env.setdefault('NUMBA_CACHE_DIR',str(ROOT/'.numba-cache'));env.setdefault('TORCH_HOME',str(ROOT/'.torch-cache'))
        flags=(subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP) if os.name=='nt' else 0
        with (ROOT/'round3_pipeline.log').open('a',encoding='utf-8',buffering=1) as stdout, (ROOT/'round3_pipeline.stderr.log').open('a',encoding='utf-8',buffering=1) as stderr:
            marker=f'\n--- Worker resume {launch.isoformat(timespec="seconds")} attempt {attempt} ---\n'
            stdout.write(marker);stdout.flush();stderr.write(marker);stderr.flush()
            worker=subprocess.Popen([sys.executable,'-X','faulthandler','-u',str(ROOT/'run_round3.py')],cwd=ROOT,env=env,stdout=stdout,stderr=stderr,creationflags=flags)
            event(status='running',attempt=attempt,max_attempts=maximum_attempts,worker_launcher_pid=worker.pid,worker_pid=None)
            while worker.poll() is None:
                state=pipeline_status();actual=state.get('pid')
                # Windows venv redirector and actual interpreter have distinct
                # PIDs. The pipeline publishes the actual Python PID itself.
                if actual==previous:actual=None
                save_status(status='running',attempt=attempt,max_attempts=maximum_attempts,worker_launcher_pid=worker.pid,worker_pid=actual,stage=state.get('stage'))
                time.sleep(5)
            code=worker.returncode
        state=pipeline_status();stage=state.get('stage')
        event(status='worker_exited',attempt=attempt,exit_code=code,exit_code_hex=exit_hex(code),stage=stage)
        if code==0 and stage in ['ready_for_vision','state_gate_not_met','stopped']:
            event(status='finished' if stage!='stopped' else 'stopped',stage=stage,exit_code=code);return 0
        if (ROOT/'STOP_REQUESTED').exists():event(status='stopped',stage=stage,exit_code=code);return 0
        if code==1 or stage=='failed' or attempt==maximum_attempts:
            event(status='failed',stage=stage,exit_code=code,exit_code_hex=exit_hex(code),reason='worker_failed_or_retry_budget_exhausted');return 1
        event(status='retrying',attempt=attempt,exit_code=code,exit_code_hex=exit_hex(code),reason='unexpected_process_exit; resume committed scene results and checkpoints')
        time.sleep(5)
    return 1

if __name__=='__main__':
    try:sys.exit(main())
    except KeyboardInterrupt:event(status='interrupted');sys.exit(130)
    except Exception as e:event(status='supervisor_failed',error=repr(e));traceback.print_exc();sys.exit(1)
