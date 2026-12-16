"""Read selected evidence from the authorized experiment over SSH."""
import subprocess

ROOT = '/home/catlab/maniskill_pusht_obstacles_20261116'
SCRIPT = r'''
from pathlib import Path
import subprocess
for name in ['artifacts/validation_regression_audit.json','artifacts/data_pipeline_audit.json','artifacts/status.json','artifacts/implementation_repair.json']:
    p=Path(name)
    print(name, p.read_text()[-7000:] if p.exists() else 'MISSING')
print(subprocess.check_output(['ps','-eo','pid,ppid,etime,time,args'],text=True).splitlines()[0])
for line in subprocess.check_output(['ps','-eo','pid,ppid,etime,time,args'],text=True).splitlines():
    if any(s in line for s in ['audit_validation.py','smoke_data_pipeline.py','train_ppo.py','run_pipeline.py']) and 'python -' not in line:
        print(line)
for name in ['logs/validation_regression_audit.log','logs/data_pipeline_audit.log']:
    p=Path(name)
    print(name,p.read_text()[-5000:] if p.exists() else 'MISSING')
'''
if __name__ == '__main__':
    r=subprocess.run(['ssh','-T','-o','ConnectTimeout=15','catlab',f'cd {ROOT} && .venv/bin/python -'],input=SCRIPT,text=True,encoding='utf-8',capture_output=True)
    print(r.stdout)
    print(r.stderr)
    raise SystemExit(r.returncode)
