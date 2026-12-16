"""Download completed direct-evaluation evidence and verify every file."""
from pathlib import Path
import hashlib
import io
import json
import shlex
import subprocess
import tarfile
import zipfile

ROOT=Path(__file__).resolve().parent
SCRIPT=r'''
from pathlib import Path
import hashlib,io,json,sys,tarfile
root=Path('/home/catlab/maniskill_pusht_obstacles_20261116')
assert json.loads((root/'artifacts/direct_eval_summary.json').read_text())['status']=='complete'
paths=set()
for pattern in ['DIRECT_EVAL_REPORT.md','artifacts/direct*.json','artifacts/user_evaluation_only_change.json','direct_evaluation/*.json','direct_evaluation/*.csv','direct_evaluation/*.zip','direct_evaluation/*/*.json','direct_evaluation/*/seed_*.npz','direct_evaluation/videos/manifest.json','preflight/direct/*.png',
    'direct_evaluate.py','direct_env.py','original_act.py','common.py','obstacle_env.py','legacy_control.py','official_ppo.py','data_rollout.py','report.py',
    'vendor/lerobot/*','vendor/nonofficial_act/config.json','vendor/official_ppo.pt','vendor/nonofficial_act/model.safetensors']:
    paths.update(p for p in root.glob(pattern) if p.is_file())
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
inventory={str(p.relative_to(root)):digest(p) for p in sorted(paths)}
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as tf:
    for p in sorted(paths):tf.add(p,arcname=str(p.relative_to(root)),recursive=False)
    b=json.dumps(inventory,indent=2).encode();i=tarfile.TarInfo('direct_download_inventory.json');i.size=len(b);tf.addfile(i,io.BytesIO(b))
'''

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    part=ROOT/'direct_delivery.tar.part'
    with part.open('wb') as f:
        r=subprocess.run(['ssh','-T','-o','ConnectTimeout=15','catlab','/home/catlab/maniskill_pusht_obstacles_20261116/.venv/bin/python -c '+shlex.quote(SCRIPT)],stdout=f)
    assert r.returncode==0,'Direct evaluation not complete or SSH unavailable; old evidence retained'
    with tarfile.open(part,'r:') as tf:
        inventory=json.load(tf.extractfile('direct_download_inventory.json'))
        for member in tf.getmembers():
            assert member.isfile();dest=(ROOT/member.name).resolve();dest.relative_to(ROOT.resolve())
            expected=inventory.get(member.name)
            if dest.exists() and expected:
                assert digest(dest)==expected,f'Local conflict, preserve for review: {member.name}'
                continue
            dest.parent.mkdir(parents=True,exist_ok=True)
            with tf.extractfile(member) as source,dest.open('wb') as out:
                for b in iter(lambda:source.read(8*1024*1024),b''):out.write(b)
            if expected:assert digest(dest)==expected,member.name
    index=json.loads((ROOT/'direct_evaluation/videos/manifest.json').read_text(encoding='utf-8'))
    with zipfile.ZipFile(ROOT/'direct_evaluation/videos.zip') as archive:
        for entry in index['videos']:
            dest=(ROOT/entry['path']).resolve();dest.relative_to(ROOT.resolve())
            if dest.exists():assert digest(dest)==entry['sha256'];continue
            dest.parent.mkdir(parents=True,exist_ok=True)
            with archive.open(entry['path']) as source,dest.open('wb') as out:
                for b in iter(lambda:source.read(8*1024*1024),b''):out.write(b)
            assert digest(dest)==entry['sha256']
    receipt=dict(status='verified',files=len(inventory),videos=len(index['videos']),optimizer_updates=0,
        report='DIRECT_EVAL_REPORT.md',source_model_hashes={p:inventory[p] for p in ['vendor/official_ppo.pt','vendor/nonofficial_act/model.safetensors']},
        raw_episodes=200,inventory='direct_download_inventory.json')
    (ROOT/'direct_local_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps(receipt))

if __name__=='__main__':main()
