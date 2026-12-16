"""Supervise long-run legacy control and fresh precision collection separately."""
import datetime,hashlib,json,os,subprocess,sys,time,traceback,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('NUMBA_CACHE_DIR',str(ROOT/'.numba-cache'))
os.environ.setdefault('TORCH_HOME',str(ROOT/'.torch-cache'))
os.environ.setdefault('PYTHONUTF8','1')
from round2_common import save_json
R4=ROOT/'round4'

def status(stage,**kwargs):
    value=dict(round=4,stage=stage,pid=os.getpid(),local_time=time.strftime('%Y-%m-%d %H:%M:%S'),**kwargs)
    save_json(R4/'pipeline_status.json',value);save_json(ROOT/'pipeline_status.json',value);print(json.dumps(value),flush=True)

def freeze():
    files=['round4_audit.py','precision_env.py','precision_collect.py','precision_physics_check.py','round4_data.py','round4_runtime.py','round4_train.py','round4_finish.py','run_round4.py','round3_models.py','round3_data.py','round4/assets/t_precision.xml']
    plan=dict(round=4,legacy=dict(start_step=20000,total_steps=100000,batch=64,lr=1e-4,ema=.995,normalization='preserved MEAN_STD',restart_warmup=1000,environment='original',original_best_success=.34),precision=dict(demos=100,terminal_coverage=.98,terminal_distance_m=.0015,terminal_angle_deg=1.5,hold_steps=5,block_width_m=.15,block_mass_kg=.21,raw_osc_limit_m=.02,effective_action_m=.004,kp=300,damping_ratio=1.2,sliding_friction=.12,solref=[.03,1.2],total_steps=100000,batch=64,lr=1e-4,ema=.995,normalization='MIN_MAX',fine_sampling_probability=.5,horizon=16,obs_steps=2,execution_steps=8,development_seeds=list(range(9100000,9100050)),confirmation_seeds=list(range(9200000,9200050))),eval_every=10000,eval_scenes=50,success_coverage=.95,gate_success_rate=.85,state_experiment_only=True,source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files})
    p=R4/'protocol.json'
    if p.exists() and json.loads(p.read_text())!=plan:raise RuntimeError('Frozen round-four protocol/source changed')
    save_json(p,plan)
    for f in files:
        dest=R4/'source_snapshot'/f;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copy2(ROOT/f,dest)
    return plan

class Job:
    def __init__(self,name,args,marker,progress):
        self.name=name;self.args=args;self.marker=R4/marker;self.progress=R4/progress;self.attempt=0;self.process=None;self.done=self.marker.exists();self.failed=False;self.exit_code=None
    def launch(self):
        self.attempt+=1;env=os.environ.copy();env['PYTHONFAULTHANDLER']='1';env['PYTHONUNBUFFERED']='1'
        stdout=(ROOT/f'round4_{self.name}.log').open('a',encoding='utf-8',buffering=1);stderr=(ROOT/f'round4_{self.name}.stderr.log').open('a',encoding='utf-8',buffering=1)
        marker=f'\n--- {self.name} attempt {self.attempt} {datetime.datetime.now().isoformat()} ---\n';stdout.write(marker);stdout.flush();stderr.write(marker);stderr.flush()
        flags=(subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP) if os.name=='nt' else 0
        self.process=subprocess.Popen([sys.executable,'-X','faulthandler','-u',*self.args],cwd=ROOT,env=env,stdout=stdout,stderr=stderr,creationflags=flags);stdout.close();stderr.close()
        self.event('started')
    def event(self,kind):
        value=dict(job=self.name,event=kind,attempt=self.attempt,exit_code=self.exit_code,exit_hex=None if self.exit_code is None else f'0x{self.exit_code&0xffffffff:08X}',local_time=time.strftime('%Y-%m-%d %H:%M:%S'))
        with (R4/'supervisor_events.jsonl').open('a') as f:f.write(json.dumps(value)+'\n')
    def poll(self):
        if self.done or self.failed:return
        if self.process is None:self.launch();return
        code=self.process.poll()
        if code is None:return
        self.exit_code=code;self.event('exited')
        if (ROOT/'STOP_REQUESTED').exists():self.done=True;return
        if code==0 and self.marker.exists():self.done=True;return
        if code==1 or self.attempt>=3:self.failed=True;return
        self.launch()
    def snapshot(self):
        try:progress=json.loads(self.progress.read_text())
        except (OSError,ValueError):progress={}
        return dict(name=self.name,attempt=self.attempt,done=self.done,failed=self.failed,launcher_pid=None if self.process is None else self.process.pid,worker_pid=progress.get('pid'),exit_code=self.exit_code,progress=progress)

def wait_jobs(jobs,stage):
    status(stage)
    while any(not j.done and not j.failed for j in jobs):
        for j in jobs:j.poll()
        save_json(R4/'supervisor_status.json',dict(pid=os.getpid(),status='running',stage=stage,local_time=time.strftime('%Y-%m-%d %H:%M:%S'),jobs=[j.snapshot() for j in jobs]))
        time.sleep(5)
    if (ROOT/'STOP_REQUESTED').exists():raise InterruptedError('Stop requested')
    return [j for j in jobs if j.failed]

def main():
    R4.mkdir(exist_ok=True);freeze()
    if (ROOT/'STOP_REQUESTED').exists():raise InterruptedError('Stop requested')
    from round4_audit import run as audit
    status('auditing_original_data');audit()
    collection=Job('collection',['precision_collect.py'],'precision_data/complete.json','precision_data/status.json')
    legacy=Job('legacy',['round4_train.py','--dataset','original'],'runs/legacy_diffusion_100k/complete.json','runs/legacy_diffusion_100k/status.json')
    failures=wait_jobs([collection,legacy],'collecting_precision_and_extending_legacy')
    if collection.failed:raise RuntimeError('Precision data collection failed; legacy control was allowed to finish')
    precision=Job('precision',['round4_train.py','--dataset','precision'],'runs/precision_diffusion_100k/complete.json','runs/precision_diffusion_100k/status.json')
    if wait_jobs([precision],'training_precision_diffusion'):raise RuntimeError('Precision diffusion failed')
    finish=Job('confirmation',['round4_finish.py'],'state_gate.json','finish_status.json')
    if wait_jobs([finish],'comparing_execution_and_confirming'):raise RuntimeError('Precision confirmation failed')
    gate=json.loads((R4/'state_gate.json').read_text())
    stage='ready_for_vision' if gate['passed'] else 'precision_gate_not_met'
    status(stage,legacy_control_failed=legacy.failed,development_success=gate['selected']['development_success'])
    save_json(R4/'supervisor_status.json',dict(pid=os.getpid(),status='finished',stage=stage,local_time=time.strftime('%Y-%m-%d %H:%M:%S')))

if __name__=='__main__':
    try:main()
    except InterruptedError:status('stopped');save_json(R4/'supervisor_status.json',dict(pid=os.getpid(),status='stopped'))
    except BaseException as e:status('failed',error=repr(e));save_json(R4/'supervisor_status.json',dict(pid=os.getpid(),status='failed',error=repr(e)));traceback.print_exc();sys.exit(1)
