"""Download reviewable protocols/audits/progress with per-file SHA verification."""
from pathlib import Path
import hashlib
import io
import json
import subprocess
import tarfile

ROOT=Path(__file__).resolve().parent
SCRIPT=r'''
from pathlib import Path
import hashlib,io,json,sys,tarfile
root=Path('/home/catlab/maniskill_pusht_obstacles_20261116')
paths=set()
for pattern in ['*.py','*.md','artifacts/**/*.json','runs/*/*.json','data/teacher/*manifest.json','data/teacher/quality_report.json','data/teacher/progress.json','data/teacher/statistics.json','data/recovery/*manifest.json','data/recovery/quality_report.json','data/recovery/progress.json','evaluation/*complete.json','evaluation/*progress.json','evaluation/*.csv','models/manifest.json','videos/manifest.json','vendor/*receipt.json','vendor/*manifest.json','preflight/*.json','preflight/*.png','preflight/original_controller/*.json','preflight/original_controller/*.mp4']:
    paths.update(p for p in root.glob(pattern) if p.is_file() and p.stat().st_size<32*1024*1024)
inventory={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as tf:
    for p in sorted(paths):tf.add(p,arcname=str(p.relative_to(root)),recursive=False)
    content=json.dumps(inventory,indent=2).encode();info=tarfile.TarInfo('local_sync_inventory.json');info.size=len(content);tf.addfile(info,io.BytesIO(content))
'''

def main():
    result=subprocess.run(['ssh','-T','-o','ConnectTimeout=15','catlab','/home/catlab/maniskill_pusht_obstacles_20261116/.venv/bin/python -c '+__import__('shlex').quote(SCRIPT)],capture_output=True)
    if result.returncode:raise RuntimeError(result.stderr.decode(errors='replace'))
    with tarfile.open(fileobj=io.BytesIO(result.stdout),mode='r:') as tf:
        for member in tf.getmembers():
            assert member.isfile()
            (ROOT/member.name).resolve().relative_to(ROOT.resolve())
        tf.extractall(ROOT,filter='data')
    inventory=json.loads((ROOT/'local_sync_inventory.json').read_text(encoding='utf-8'))
    for name,digest in inventory.items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    print(f'Synchronized and SHA-verified {len(inventory)} evidence files; final raw/model/video downloads remain separate deliverables')

if __name__=='__main__':main()
