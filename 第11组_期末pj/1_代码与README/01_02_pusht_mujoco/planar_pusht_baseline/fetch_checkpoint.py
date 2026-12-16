"""Resume and verify HTTP byte ranges from the authors' public checkpoint."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time
import requests

ROOT=Path(__file__).resolve().parent
URL='https://diffusion-policy.cs.columbia.edu/data/experiments/image/pusht/diffusion_policy_cnn/train_0/checkpoints/epoch=0500-test_mean_score=0.884.ckpt'


def main():
    dest=ROOT/'public/D0_official_rgb_cnn.ckpt'
    parts=ROOT/'public/checkpoint_parts';parts.mkdir(exist_ok=True)
    head=requests.head(URL,timeout=30);head.raise_for_status();size=int(head.headers['content-length'])
    chunk=16*1024*1024;n=(size+chunk-1)//chunk;start=time.time()
    def fetch(k):
        low=k*chunk;high=min(size,(k+1)*chunk)-1;p=parts/f'{k:04d}.part'
        if p.exists() and p.stat().st_size==high-low+1:return p
        for attempt in range(4):
            try:
                with requests.get(URL,headers={'Range':f'bytes={low}-{high}','Accept-Encoding':'identity'},stream=True,timeout=(20,90)) as r:
                    r.raise_for_status();assert r.status_code==206,(r.status_code,r.headers)
                    assert r.headers['Content-Range'].startswith(f'bytes {low}-{high}/')
                    tmp=p.with_suffix('.tmp')
                    with tmp.open('wb') as f:
                        for b in r.iter_content(1024*1024):f.write(b)
                assert tmp.stat().st_size==high-low+1
                tmp.replace(p);return p
            except Exception:
                if attempt==3:raise
                time.sleep(2)
    completed=0
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        futures=[pool.submit(fetch,k) for k in range(n)]
        for f in concurrent.futures.as_completed(futures):
            f.result();completed+=1
            if completed%4==0 or completed==n:
                status=dict(status='downloading',completed_parts=completed,total_parts=n,downloaded_bytes=sum(p.stat().st_size for p in parts.glob('*.part')),total_bytes=size,elapsed_seconds=time.time()-start)
                temp=ROOT/'artifacts/download_progress.tmp';temp.write_text(json.dumps(status));temp.replace(ROOT/'artifacts/download_progress.json')
                print(json.dumps(status),flush=True)
    assembled=dest.with_suffix('.assembled');h=hashlib.sha256()
    with assembled.open('wb') as out:
        for k in range(n):
            with (parts/f'{k:04d}.part').open('rb') as f:
                for b in iter(lambda:f.read(8*1024*1024),b''):out.write(b);h.update(b)
    assert assembled.stat().st_size==size
    assembled.replace(dest)
    (ROOT/'artifacts/download_verified.json').write_text(json.dumps(dict(status='complete',bytes=size,sha256=h.hexdigest(),url=URL,etag=head.headers.get('etag'),range_parts=n)))


if __name__=='__main__':main()
