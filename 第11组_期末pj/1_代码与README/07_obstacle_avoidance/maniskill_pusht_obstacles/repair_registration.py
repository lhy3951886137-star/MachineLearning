"""Record an implementation-only revision after preserving the aborted attempt."""
import os
import subprocess
from common import ROOT,read,save,sha,now

def main():
    expected='7a750d23e3d7b1d726a50897439672c365e577fcca3f8b2ac7cc42a0335eca22'
    assert sha(ROOT/'artifacts/rl_protocol.json')==expected
    assert read('artifacts/validation_regression_audit.json')['status']=='PASS'
    assert read('artifacts/data_pipeline_audit.json')['status']=='PASS'
    assert read('artifacts/obstacle_interface_audit.json')['status']=='PASS'
    archive=ROOT/'artifacts/implementation_revision0'
    assert (archive/'archive_manifest.json').exists()
    manifest=read('artifacts/rl_source_manifest.json')
    for name,digest in manifest['files'].items():
        if name not in ['train_ppo.py','obstacle_env.py']:
            assert sha(ROOT/name)==digest,name
    original=sha(ROOT/'artifacts/rl_source_manifest.json')
    save('artifacts/implementation_revision0/rl_source_manifest.before_repair.json',manifest)
    for name in ['train_ppo.py','obstacle_env.py']:manifest['files'][name]=sha(ROOT/name)
    manifest.update(implementation_revision=1,original_manifest_sha256=original,repair_record='artifacts/implementation_repair.json',revised_beijing=now())
    save('artifacts/rl_source_manifest.json',manifest)
    record=read('artifacts/implementation_repair.json')
    record.update(status='PASS',implementation_revision=1,source_changes=['train_ppo.py','obstacle_env.py'],
        fixes=['Use no_grad around physical evaluation, never inference tensors in mutable physics buffers',
               'Refresh new qpos forward kinematics before sampling cube clearance; previous episode TCP cache must not affect layouts',
               'Rebuild scene for every paired evaluation/collection replay to clear previous contact-solver warm starts',
               'Save progress/checkpoint every PPO iteration; preserve failure checkpoint and actual executed step counter'],
        repaired_actor_step0_reference=read('artifacts/validation_regression_audit.json')['first'],
        invalid_old_obstacle_metrics='Revision0 initial67.5% used stale robot-pose layout filtering; do not compare it with repaired results',
        protocol_unchanged=True,reward_budget_thresholds_unchanged=True,
        repeated_validation='80 episodes, identical initial observations and all repeated summary values',
        actual_prefix_replay_state_error=0,actual_prefix_replay_physics_error=0,extra_aborted_environment_steps=2097152,
        original_source_and_partial_attempt='artifacts/implementation_revision0',updated_beijing=now())
    save('artifacts/implementation_repair.json',record)
    registration=read('artifacts/rl_registration.json');registration.update(implementation_revision=1,repair_record='artifacts/implementation_repair.json',revised_beijing=now())
    save('artifacts/rl_registration.json',registration)
    assert not (ROOT/'runs/ppo/progress.json').exists()
    save('artifacts/status.json',dict(status='registered',stage='obstacle_PPO',physical_gpu=2,implementation_revision=1,
        extra_aborted_environment_steps=2097152,optimizer_updates=0,running={},updated_beijing=now()))
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONUNBUFFERED':'1'}
    with (ROOT/'logs/coordinator.log').open('a') as log:
        p=subprocess.Popen([str(ROOT/'.venv/bin/python'),'run_pipeline.py'],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print(dict(repair='PASS',coordinator_pid=p.pid,protocol_sha256=expected),flush=True)

if __name__=='__main__':main()
