"""Isolated official CNN Diffusion Policy dependencies and public checkpoint."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import time
import tarfile

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
URL = 'https://diffusion-policy.cs.columbia.edu/data/experiments/image/pusht/diffusion_policy_cnn/'


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def run(args):
    print('RUN', ' '.join(map(str, args)), flush=True)
    subprocess.run(list(map(str, args)), check=True)


def main():
    for name in ('artifacts', 'logs', 'upstream', 'public', 'outputs', 'runs', 'configs'):
        (ROOT / name).mkdir(exist_ok=True)
    save(ROOT / 'artifacts/bootstrap_status.json', dict(status='running', pid=os.getpid(), stage='isolated_dependencies'))
    py = ROOT / '.venv/bin/python'
    if not py.exists():
        run([sys.executable, '-m', 'venv', ROOT / '.venv'])
        site = next((ROOT / '.venv/lib').glob('python*/site-packages'))
        # Read existing CUDA/simulator packages; all new packages stay in this round.
        (site / 'pusht_base.pth').write_text('\n'.join(x for x in sys.path if x.endswith('site-packages')) + '\n')
    run([py, '-m', 'pip', 'install', 'diffusers==0.11.1', 'huggingface_hub==0.25.2',
         'hydra-core==1.3.2', 'dill==0.3.9', 'robomimic==0.2.0'])
    repo = ROOT / 'upstream/diffusion_policy'
    rev = (BASE/'artifacts/environment_commit.txt').read_text().strip()
    if not (repo / 'diffusion_policy/policy/diffusion_unet_hybrid_image_policy.py').exists():
        archive=ROOT/'upstream/official_source.tar.gz'
        run(['curl','--fail','--location','--retry','2','--connect-timeout','15','--max-time','180',
             '--output',archive,'https://codeload.github.com/real-stanford/diffusion_policy/tar.gz/'+rev])
        repo.mkdir(exist_ok=True)
        with tarfile.open(archive) as tar:
            for member in tar.getmembers():
                if not member.isfile(): continue
                rel=Path(*Path(member.name).parts[1:])
                target=repo/rel
                assert target.resolve().is_relative_to(repo.resolve())
                target.parent.mkdir(parents=True,exist_ok=True)
                with tar.extractfile(member) as src, target.open('wb') as dst:
                    import shutil
                    shutil.copyfileobj(src,dst)
    save(ROOT / 'artifacts/upstream.json', dict(repository='https://github.com/real-stanford/diffusion_policy', revision=rev))
    (ROOT / 'artifacts/packages.txt').write_text(subprocess.check_output([py, '-m', 'pip', 'freeze'], text=True))
    save(ROOT / 'artifacts/bootstrap_status.json', dict(status='running', pid=os.getpid(), stage='public_checkpoint_download'))
    for name, relative in [('official_config.yaml', 'config.yaml')]:
        dest = ROOT / 'public' / name
        if not dest.exists() or dest.stat().st_size < (100000000 if name.endswith('.ckpt') else 100):
            run(['curl', '--fail', '--location', '--retry', '3', '--connect-timeout', '20',
                 '--speed-limit', '1024', '--speed-time', '180', '--output', dest, URL + relative])
    if not (ROOT/'artifacts/download_verified.json').exists():
        run([py,ROOT/'fetch_checkpoint.py'])
    ckpt = ROOT / 'public/D0_official_rgb_cnn.ckpt'
    h = hashlib.sha256()
    with ckpt.open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''):
            h.update(b)
    save(ROOT / 'artifacts/public_checkpoint_source.json', dict(
        url=URL+'train_0/checkpoints/epoch=0500-test_mean_score=0.884.ckpt',
        sha256=h.hexdigest(), bytes=ckpt.stat().st_size, public_training_seed_index=0,
        selection='first official image CNN training seed; published best checkpoint, no local score selection',
        public_score_note='0.884 is the published mean maximum reward, NOT 88.4% task success',
        checkpoint_role='external pretrained reference; training demonstrations can overlap our held-out demonstration split'))
    save(ROOT / 'artifacts/bootstrap_status.json', dict(status='complete', pid=os.getpid(), stage='ready', completed_unix=time.time()))


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        save(ROOT / 'artifacts/bootstrap_status.json', dict(status='failed', pid=os.getpid(), error=repr(exc)))
        raise
