"""Fetch completed original final evidence and models, preserving local conflicts."""
from pathlib import Path
import hashlib
import json
import shlex
import subprocess
import tarfile
import zipfile

ROOT=Path(__file__).resolve().parent
REMOTE='/home/catlab/maniskill_pusht_obstacles_20261116'
SCRIPT=r'''
from pathlib import Path
import hashlib,io,json,sys,tarfile
root=Path('/home/catlab/maniskill_pusht_obstacles_20261116')
status=json.loads((root/'artifacts/status.json').read_text())
assert status['status']=='complete' and (root/'artifacts/final_summary.json').exists(),'Full pipeline not complete; preserve checks'
paths=set()
for pattern in ['FINAL_REPORT.md','artifacts/final*.json','artifacts/*protocol.json','artifacts/*source_manifest.json','artifacts/*audit.json','artifacts/*repair.json',
    'evaluation/*.csv','evaluation/*.zip','evaluation/*complete.json','evaluation/*/*.json','evaluation/*/seed_*.npz','videos/**/*.json','models/**/*.json','models/**/*.safetensors']:
    paths.update(p for p in root.glob(pattern) if p.is_file())
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
inventory={str(p.relative_to(root)):digest(p) for p in sorted(paths)}
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as tf:
    for p in sorted(paths):tf.add(p,arcname=str(p.relative_to(root)),recursive=False)
    b=json.dumps(inventory,indent=2).encode();i=tarfile.TarInfo('final_download_inventory.json');i.size=len(b);tf.addfile(i,io.BytesIO(b))
'''

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    part=ROOT/'final_delivery.tar.part'
    with part.open('wb') as out:
        result=subprocess.run(['ssh','-T','-o','ConnectTimeout=15','catlab',f'{REMOTE}/.venv/bin/python -c '+shlex.quote(SCRIPT)],stdout=out)
    assert result.returncode==0,'Final artifacts are not ready or SSH failed; no existing result was replaced'
    with tarfile.open(part,'r:') as tf:
        inventory=json.load(tf.extractfile('final_download_inventory.json'))
        for member in tf.getmembers():
            assert member.isfile();destination=(ROOT/member.name).resolve();destination.relative_to(ROOT.resolve())
            expected=inventory.get(member.name)
            if destination.exists() and expected:
                assert digest(destination)==expected,f'Local evidence conflict, preserve both for review: {destination}'
                continue
            destination.parent.mkdir(parents=True,exist_ok=True)
            with tf.extractfile(member) as source,destination.open('wb') as out:
                for block in iter(lambda:source.read(8*1024*1024),b''):out.write(block)
            if expected:assert digest(destination)==expected,member.name
    # Keep the verified ZIP and unpack indexed clips for direct local playback.
    video_index=json.loads((ROOT/'videos/manifest.json').read_text(encoding='utf-8'))
    with zipfile.ZipFile(ROOT/'evaluation/final_videos.zip') as archive:
        for entry in video_index['videos']:
            destination=(ROOT/entry['path']).resolve();destination.relative_to(ROOT.resolve())
            if destination.exists():
                assert digest(destination)==entry['sha256'],entry['path']
                continue
            destination.parent.mkdir(parents=True,exist_ok=True)
            with archive.open(entry['path']) as source,destination.open('wb') as out:
                for block in iter(lambda:source.read(8*1024*1024),b''):out.write(block)
            assert digest(destination)==entry['sha256'],entry['path']
    receipt=dict(status='verified',files=len(inventory),download_sha256=digest(part),inventory='final_download_inventory.json',
        models='models/manifest.json',original_frames='evaluation/<canonical>/seed_239xxxx.npz',videos='evaluation/final_videos.zip',report='FINAL_REPORT.md')
    (ROOT/'local_delivery_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps(receipt))

if __name__=='__main__':main()
