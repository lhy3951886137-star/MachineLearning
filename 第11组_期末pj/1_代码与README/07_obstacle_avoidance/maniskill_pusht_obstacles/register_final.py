"""Pre-register sealed independent comparison before seeing any final layout."""
from common import ROOT,read,save,sha,now

def main():
    assert read('artifacts/data_pipeline_audit.json')['status']=='PASS'
    assert read('artifacts/report_logic_audit.json')['status']=='PASS'
    assert not (ROOT/'artifacts/final_test_unseal.json').exists()
    assert not (ROOT/'artifacts/final_registration.json').exists()
    config=dict(version=1,registered_beijing=now(),physical_gpu=2,maximum_parallel_inference_workers=1,
        labels=['PPO_official','PPO_obstacle','ACT_official','ACT_transfer','ACT_official_corrected','ACT_transfer_corrected'],
        same_environment='Frozen PushTThreeCubes-v1;43D state,3D normalized EE action; official source translation-only IK',
        seeds=list(range(2390000,2390100)),batch_envs=20,maximum_controls=150,control_dt_seconds=.05,
        reset='Rebuild physical scene each batch; identical original seed list and slot; verify exact initial43D observation, complete physical state and initialRGB',
        selection='Only prior development-selected frozen checkpoints; no further training/selection from final outcomes',
        aliases='Deterministic deployment actor content signature; identical policies share one canonical physical rollout and explicit alias label',
        primary_contrast='ACT_transfer minus ACT_official after equal15,000 updates and same teacher data; compatible nonofficial tensor transfer versus official implementation random init',
        additional_contrasts=['PPO_obstacle minus PPO_official','ACT_transfer_corrected minus ACT_official_corrected',
            'ACT_official_corrected minus ACT_official','ACT_transfer_corrected minus ACT_transfer'],
        success='Coverage>=.90 with no preceding robot-link/T contact with any cube; first success or collision terminates; horizon150',
        bootstrap_seed=20261116,bootstrap_repetitions=10000,intervals='Binary success/collision Wilson95%; means and all paired differences common-layout bootstrap95%',
        inference_cost='CUDA-synchronized forward time for batch20; report batch latency and amortized ms per environment decision, not single-env serial latency;H1PPO/H5ACT',
        metrics=dict(tcp_direction_reversals='Consecutive actualTCP displacement cosine<-.5 with each displacement>1e-4m',
            command_total_variation_m='Sum norm differences of actual normalized EE commands scaled by official0.1m action range',
            coverage_cumulative_drop='Sum positive declines from initial/prefix coverage through all actual post-control coverage',
            estimated_T_angular_velocity_total_variation_rad_s='T yaw from recorded quaternion; wrapped differences/dt=.05s; sum abs changes in this estimated angular velocity',
            per100controls='Each cumulative oscillation metric multiplied by100/actual control count; cumulative values depend on episode duration'),
        failure_categories='Any obstacle contact (robot and/orT), otherwise horizon timeout; record success and final/max coverage for every actual trajectory',
        videos='All canonical failures and fixed first5 final seeds per canonical from original same-run saved frames; never rerun policy or physics to obtain videos',
        evidence='Record pre/post state, full physical state, actual commands, joint targets, coverage and realRGB every control; journal before individual commits; preserve partial outputs',
        limitations=['Single training seed42 exploratory; layout intervals exclude training-seed variance; no confirmatory multiple-comparison claims',
            'All actors here are43D privileged simulation-state policies; not RGB deployment',
            'Official branchACT means official stateACT computation randomly initialized, not a claimed official pretrained ACT',
            'Nonofficial RGB pretrained ACT contributes compatible Transformer/CVAE weights only; original image and2D interfaces are discarded',
            'Both ACT branches share selected official-initialized PPO teacher data; primary contrast isolates compatibleACT initialization in this pipeline, not teacher provenance',
            'Correction effect includes5000 additional updates and new failure-state data; no pure-continuation causal attribution',
            'Official PPO public training overlaps its own original task distribution; these new obstacle layouts are this experiment held-out set',
            'Prior xArm7 MuJoCo reaching differs in robot/task/obs/actions; its success rate cannot directly enter this comparison',
            'Archived aborted PPO attempt consumed2,097,152 additional transitions; current registered learning budget unchanged'])
    save('artifacts/final_protocol.json',config)
    files=['final_eval.py','report.py']
    save('artifacts/final_source_manifest.json',dict(files={p:sha(ROOT/p) for p in files},protocol_sha256=sha(ROOT/'artifacts/final_protocol.json'),registered_beijing=now()))
    save('artifacts/final_registration.json',dict(status='registered',
        source_manifests=['artifacts/rl_source_manifest.json','artifacts/distillation_source_manifest.json','artifacts/correction_source_manifest.json','artifacts/final_source_manifest.json'],
        protocol_sha256=sha(ROOT/'artifacts/final_protocol.json'),required_before_execution='All training genuinely complete; teacher and recovery quality PASS; all selected model SHAs frozen before unsealing',registered_beijing=now()))
    print('Final comparison registered, final layouts still sealed',sha(ROOT/'artifacts/final_protocol.json'),flush=True)

if __name__=='__main__':main()
