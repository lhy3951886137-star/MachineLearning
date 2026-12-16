"""Stage-gated serial GPU2 coordinator; missing registration is never completion."""
from pathlib import Path
import fcntl
import json
import os
import subprocess
import time
import traceback
from common import ROOT, read, save, sha, now

STAGES = [
    ('obstacle_PPO', ['train_ppo.py'], 'runs/ppo/train_complete.json', 'artifacts/rl_registration.json'),
    ('teacher_demonstrations', ['collect_teacher.py'], 'data/teacher/collection_complete.json', 'artifacts/distillation_registration.json'),
    ('ACT_official', ['train_act.py','--branch','official','--phase','base'], 'runs/ACT_official/train_complete.json', 'artifacts/distillation_registration.json'),
    ('ACT_transfer', ['train_act.py','--branch','transfer','--phase','base'], 'runs/ACT_transfer/train_complete.json', 'artifacts/distillation_registration.json'),
    ('ACT_failure_corrections', ['collect_corrections.py'], 'data/recovery/collection_complete.json', 'artifacts/correction_registration.json'),
    ('ACT_official_corrected', ['train_act.py','--branch','official','--phase','correction'], 'runs/ACT_official_corrected/train_complete.json', 'artifacts/correction_registration.json'),
    ('ACT_transfer_corrected', ['train_act.py','--branch','transfer','--phase','correction'], 'runs/ACT_transfer_corrected/train_complete.json', 'artifacts/correction_registration.json'),
    ('independent_comparison', ['final_eval.py'], 'evaluation/final_complete.json', 'artifacts/final_registration.json'),
    ('statistics_and_videos', ['report.py'], 'artifacts/final_summary.json', 'artifacts/final_registration.json'),
]


def update(**fields):
    state = read('artifacts/status.json') if (ROOT/'artifacts/status.json').exists() else {}
    state.update(fields, updated_beijing=now(), coordinator_pid=os.getpid())
    state['completed_training'] = [n for n in ['ppo','ACT_official','ACT_transfer','ACT_official_corrected','ACT_transfer_corrected'] if (ROOT/'runs'/n/'train_complete.json').exists()]
    state['registered_training'] = ['ppo','ACT_official','ACT_transfer','ACT_official_corrected','ACT_transfer_corrected']
    save('artifacts/status.json', state)


def admission():
    stable = 0
    while stable < 3:
        free, util = map(int, subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'], text=True).strip().split(','))
        # Other users may share compute; admit on memory reserve without preempting any process.
        stable = stable+1 if free >= 8192 else 0
        if stable < 3:
            time.sleep(5)


def main():
    lock = (ROOT/'gpu2_pipeline.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    for stage, command, marker, registration in STAGES:
        if (ROOT/marker).exists():
            continue
        if not (ROOT/registration).exists():
            update(status='awaiting_stage_registration', stage=stage, running={}, required_registration=registration)
            return
        spec = read(registration)
        for manifest_name in spec['source_manifests']:
            manifest = read(manifest_name)
            for name, expected in manifest['files'].items():
                assert sha(ROOT/name) == expected, name
        if stage == 'teacher_demonstrations':
            assert read('artifacts/ppo_teacher_decision.json')['accepted'], 'Frozen teacher success gate failed; do not lower it'
        if stage.endswith('_corrected'):
            assert read('data/recovery/quality_report.json')['accepted'], 'Recovery quality gate failed'
        gpu = stage != 'statistics_and_videos'
        update(status='waiting_for_resources', stage=stage, running={})
        if gpu:
            admission()
        env = {**os.environ, 'CUDA_DEVICE_ORDER':'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES':'2' if gpu else '',
               'OMP_NUM_THREADS':'4', 'OPENBLAS_NUM_THREADS':'1', 'PYTHONUNBUFFERED':'1', 'VK_ICD_FILENAMES':'/etc/vulkan/icd.d/nvidia_icd.json'}
        log = ROOT/'logs'/f'{stage}.log'
        with log.open('a') as f:
            child = subprocess.Popen([str(ROOT/'.venv/bin/python')]+command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)
        update(status='running', stage=stage, running=dict(task=stage,pid=child.pid,log=str(log),physical_gpu=2 if gpu else None))
        code = child.wait()
        update(running={})
        assert code == 0 and (ROOT/marker).exists(), f'{stage} failed or missing completion marker; see {log}'
    assert read('artifacts/final_summary.json')['status'] == 'complete'
    update(status='complete', stage='complete', running={})


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        update(status='needs_attention', error=repr(error), traceback=traceback.format_exc(), running={})
        raise
