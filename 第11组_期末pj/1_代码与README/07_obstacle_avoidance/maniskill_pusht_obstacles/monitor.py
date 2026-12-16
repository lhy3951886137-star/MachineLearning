"""Read-only process/training inspection; writes only a derived snapshot."""
import re
import subprocess
import time
from pathlib import Path
import psutil
from common import ROOT,read,save,sha,now,gpu_snapshot


def optional(name):
    return read(name) if (ROOT/name).exists() else None


def main():
    state=optional('artifacts/status.json') or {}
    previous=optional('artifacts/latest_snapshot.json') or {}
    processes=[]
    for p in psutil.process_iter(['pid','ppid','cmdline','cpu_times','status','create_time']):
        try:
            command=' '.join(p.info['cmdline'] or [])
            cwd=p.cwd()
            if cwd!=str(ROOT) or not command or any(x in command for x in ['monitor.py','python -']):continue
            if '.venv/bin/python' not in command:continue
            cpu=p.info['cpu_times'].user+p.info['cpu_times'].system
            prior=next((q for q in previous.get('processes',[]) if q['pid']==p.pid),{})
            processes.append(dict(pid=p.pid,ppid=p.info['ppid'],command=command,status=p.info['status'],cpu_seconds=cpu,
                cpu_seconds_since_previous=cpu-prior['cpu_seconds'] if prior else None,age_seconds=time.time()-p.info['create_time']))
        except (psutil.NoSuchProcess,psutil.AccessDenied):continue
    progress={}
    for name in ['ppo','ACT_official','ACT_transfer','ACT_official_corrected','ACT_transfer_corrected']:
        progress[name]={k:optional(f'runs/{name}/{k}.json') for k in ['progress','validation','best_validation','train_complete']}
    failed=[];source_count=0;protocol_count=0
    for manifest in sorted((ROOT/'artifacts').glob('*source_manifest.json')):
        spec=read(manifest.relative_to(ROOT))
        for name,digest in spec.get('files',{}).items():
            source_count+=1
            if not (ROOT/name).exists() or sha(ROOT/name)!=digest:failed.append(name)
    for reg in sorted((ROOT/'artifacts').glob('*registration.json')):
        spec=read(reg.relative_to(ROOT))
        protocol=reg.with_name(reg.stem.replace('_registration','_protocol')+'.json')
        if protocol.exists() and 'protocol_sha256' in spec:
            protocol_count+=1
            if sha(protocol)!=spec['protocol_sha256']:failed.append(str(protocol.relative_to(ROOT)))
    logs=[]
    cancelled=(ROOT/'artifacts/user_evaluation_only_change.json').exists()
    log_names=['direct_evaluation'] if cancelled else ['coordinator','obstacle_PPO','teacher_demonstrations','ACT_official','ACT_transfer','ACT_failure_corrections','ACT_official_corrected','ACT_transfer_corrected','independent_comparison','statistics_and_videos']
    for name in log_names:
        p=ROOT/f'logs/{name}.log'
        if not p.exists():continue
        tail=p.read_text(errors='replace')[-24000:]
        errors=[line[-500:] for line in tail.splitlines() if re.search(r'Traceback|\bNaN\b|\bnan\b|\binf\b|CUDA out of memory|CUDA error|OutOfMemoryError|AssertionError|RuntimeError',line)]
        logs.append(dict(path=str(p.relative_to(ROOT)),mtime_age_seconds=time.time()-p.stat().st_mtime,bytes=p.stat().st_size,current_error_lines=errors[-8:]))
    active=state.get('stage');derived_updates={name:((p['progress'] or {}).get('optimizer_updates',(p['progress'] or {}).get('step',0))) for name,p in progress.items()}
    result=dict(observed_beijing=now(),ssh_confirmed=True,status=state.get('status'),stage=active,
        physical_gpu=2,gpu2=gpu_snapshot(),running=state.get('running'),coordinator_pid=state.get('coordinator_pid'),processes=processes,
        registered_training=state.get('registered_training',[]),
        completed_training=[name for name,p in progress.items() if (p['train_complete'] or {}).get('status')=='complete'],
        skipped_training=[name for name,p in progress.items() if (p['train_complete'] or {}).get('status','').startswith('skipped')],
        completed_stage_markers=state.get('completed_training',[]),
        actual_current_optimizer_updates=derived_updates,training=progress,
        teacher_collection=optional('data/teacher/progress.json'),teacher_quality=optional('data/teacher/quality_report.json'),
        correction_collection=optional('data/recovery/progress.json'),correction_quality=optional('data/recovery/quality_report.json'),
        final_complete=optional('evaluation/final_complete.json'),video_progress=optional('evaluation/video_progress.json'),
        final_summary=optional('artifacts/final_summary.json'),
        evaluation_only=cancelled,optimizer_updates_for_current_evaluation=0 if cancelled else None,
        direct_evaluation=optional('direct_evaluation/progress.json'),direct_videos=optional('direct_evaluation/video_progress.json'),
        direct_summary=optional('artifacts/direct_eval_summary.json'),
        final_episodes={p.parent.name:read(p.relative_to(ROOT)).get('episodes',0) for p in (ROOT/'evaluation').glob('*/progress.json')} if (ROOT/'evaluation').exists() else {},
        logs=logs,freeze_audit=dict(status='PASS' if not failed else 'FAIL',checked_source_entries=source_count,checked_protocols=protocol_count,mismatches=sorted(set(failed))),
        implementation_repair=optional('artifacts/implementation_repair.json'),
        interpretation='GPU utilization and memory are whole-card totals and may include other users; low utilization or sleep alone is not a hang; archived revision0 logs excluded')
    save('artifacts/latest_snapshot.json',result)
    print(__import__('json').dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
