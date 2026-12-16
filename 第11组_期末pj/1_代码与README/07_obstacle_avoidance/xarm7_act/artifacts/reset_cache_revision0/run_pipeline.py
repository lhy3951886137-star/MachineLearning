"""GPU2-only serial pipeline, isolated from GPU0's BID coordinator and environment."""
import os,sys,subprocess,time,fcntl,traceback,shutil
from common import ROOT,read,save,sha,verify,beijing,GPU_UUID

state={};child=None


def update(**kw):
    state.update(kw);state['updated_beijing']=beijing();save(ROOT/'artifacts/status.json',state)


def available():
    text=subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    uuid,free,util=text.strip().split(',');assert uuid==GPU_UUID
    return int(free)>=20000 and int(util)<=20


def one(task,args,stage,gpu=True):
    global child
    update(stage=stage,status='waiting_for_resources',running={});stable=0
    if gpu:
        while stable<3:
            stable=stable+1 if available() else 0
            if stable<3:time.sleep(5)
    log=ROOT/'logs'/f'{task}.log'
    env={**os.environ,'CUDA_DEVICE_ORDER':'PCI_BUS_ID','CUDA_VISIBLE_DEVICES':'2' if gpu else '',
        'MUJOCO_GL':'egl','MUJOCO_EGL_DEVICE_ID':'2','OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'1',
        'CUBLAS_WORKSPACE_CONFIG':':4096:8','PYTHONUNBUFFERED':'1'}
    with log.open('a') as f:child=subprocess.Popen([str(ROOT/'.venv/bin/python')]+args,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
    update(status='running',running=dict(task=task,pid=child.pid,physical_gpu=2 if gpu else None,log=str(log)))
    code=child.wait();update(running={});assert code==0,f'{task} exited {code}; see {log}; outputs retained'


def freeze():
    import hashlib,torch
    models={};fingerprints={}
    for label in ['base','finetune']:
        complete=read(ROOT/'runs'/label/'train_complete.json');assert complete['status']=='complete'
        p=ROOT/'runs'/label/'best.pt';assert sha(p)==complete['best_sha256']
        actor=torch.load(p,map_location='cpu',weights_only=False)['actor'];h=hashlib.sha256()
        for name,t in sorted(actor.items()):h.update(name.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
        fingerprints[label]=h.hexdigest();models[label]=dict(checkpoint=str(p.relative_to(ROOT)),checkpoint_sha256=sha(p),actor_content_sha256=h.hexdigest(),selected_step=complete['best_step'])
        del actor
    if read(ROOT/'runs/finetune/train_complete.json')['parent_retained']:
        assert fingerprints['base']==fingerprints['finetune'];models['finetune']['alias_of']='base'
    save(ROOT/'artifacts/frozen_models.json',dict(models=models,frozen_beijing=beijing(),protocol_sha256=sha(ROOT/'artifacts/protocol.json'),controllers_frozen=True))
    save(ROOT/'artifacts/final_unseal.json',dict(unsealed_beijing=beijing(),models_and_controller_frozen=True,final_model_catalog_sha256=sha(ROOT/'artifacts/frozen_models.json'),source_manifest_sha256=sha(ROOT/'artifacts/source_manifest.json')))


def main():
    global state
    lock=(ROOT/'gpu2.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    verify();assert shutil.disk_usage(ROOT).free>=20*2**30
    state=read(ROOT/'artifacts/status.json');assert state['status'] in ['registered','waiting_for_resources']
    update(pid=os.getpid(),status='running',running={})
    for split in ['base_train','base_val']:
        if not (ROOT/'data'/split/'manifest.json').exists():one('collect_'+split,['collect.py','--split',split],'base_demonstration_collection')
    if not (ROOT/'runs/base/train_complete.json').exists():one('train_base',['train.py','--stage','base'],'xarm7_control_adaptation')
    if 'base' not in state['completed_training']:state['completed_training'].append('base');update()
    for split in ['obstacle_train','obstacle_val']:
        if not (ROOT/'data'/split/'manifest.json').exists():one('collect_'+split,['collect.py','--split',split],'three_cube_obstacle_demonstration_collection')
    if not (ROOT/'runs/finetune/train_complete.json').exists():one('train_finetune',['train.py','--stage','finetune'],'obstacle_finetuning')
    if 'finetune' not in state['completed_training']:state['completed_training'].append('finetune');update()
    verify()
    if not (ROOT/'artifacts/frozen_models.json').exists():freeze()
    for label,item in read(ROOT/'artifacts/frozen_models.json')['models'].items():
        if not item.get('alias_of') and not (ROOT/'evaluation'/label/'complete.json').exists():one('evaluate_'+label,['evaluate.py','--label',label],'independent_layout_evaluation')
    one('report',['report.py'],'statistics_and_same_run_video_export',gpu=False)
    assert read(ROOT/'artifacts/final_summary.json')['status']=='complete'
    verify();update(status='complete',stage='complete',running={})


if __name__=='__main__':
    try:main()
    except BaseException as exc:
        if child is not None and child.poll() is None:child.terminate()
        if state:update(status='needs_attention',error=repr(exc),traceback=traceback.format_exc())
        raise
