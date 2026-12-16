"""Encode saved final-run frames only; never rerun a policy or simulator."""
import concurrent.futures
import csv
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile
os.environ['IMAGEIO_FFMPEG_EXE']='/usr/bin/ffmpeg'
import cv2
import imageio.v2 as imageio
import numpy as np

ROOT=Path(__file__).resolve().parent
cv2.setNumThreads(1)


def read(path):return json.loads(Path(path).read_text())


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False));temp.replace(path)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def write_video(path,frames):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with imageio.get_writer(str(path),fps=10,codec='libx264',macro_block_size=1,
            ffmpeg_params=['-crf','20','-pix_fmt','yuv420p','-movflags','+faststart','-threads','2']) as writer:
        for frame in frames:writer.append_data(np.ascontiguousarray(frame,dtype=np.uint8))
    assert path.exists() and path.stat().st_size>0


def load_case(label,seed):
    stem=ROOT/'outputs/final'/label/f'seed_{seed}';case=read(stem.with_suffix('.json'))
    with np.load(stem.with_suffix('.npz')) as z:
        pre=z['images_pre'];post=z['post_frames96']
        assert len(pre)==len(post)==len(case['trace'])==case['summary']['steps']
        frames=np.concatenate([pre[:1],post],axis=0)
    initial=case['trace'][0]['initial_coverage']
    cov=np.r_[initial,[r['coverage'] for r in case['trace']]]
    return dict(label=label,seed=seed,case=case,frames=frames,cov=cov,peak=np.maximum.accumulate(cov),stem=stem)


def panel(item,index):
    i=min(index,len(item['frames'])-1);canvas=np.full((432,384,3),255,np.uint8)
    canvas[48:]=cv2.resize(item['frames'][i],(384,384),interpolation=cv2.INTER_NEAREST)
    ended=index>=len(item['frames'])-1
    one=f"{item['label']} seed{item['seed']} t={i/10:.1f}s"+(' END' if ended else '')
    two=f"coverage {item['cov'][i]:.3f}   peak {item['peak'][i]:.3f}"
    cv2.putText(canvas,one,(8,18),cv2.FONT_HERSHEY_SIMPLEX,.44,(25,25,25),1,cv2.LINE_AA)
    cv2.putText(canvas,two,(8,38),cv2.FONT_HERSHEY_SIMPLEX,.44,(25,25,25),1,cv2.LINE_AA)
    return canvas


def encode_job(job):
    out=ROOT/'final/videos'/job['video']
    if job['kind']=='failure':
        item=load_case(job['model'],job['seed']);write_video(out,(panel(item,i) for i in range(len(item['frames']))))
        source=[str(item['stem'].with_suffix('.npz'))]
    else:
        items=[load_case(label,job['seed']) for label in job['models']]
        assert len(items)==4
        assert all(x['case']['initial_state']==items[0]['case']['initial_state'] for x in items)
        def frames():
            for i in range(max(len(x['frames']) for x in items)):
                yield np.vstack([np.hstack([panel(items[0],i),panel(items[1],i)]),
                                 np.hstack([panel(items[2],i),panel(items[3],i)])])
        write_video(out,frames());source=[str(x['stem'].with_suffix('.npz')) for x in items]
    return dict(**job,path=str(out),bytes=out.stat().st_size,sha256=sha(out),raw_frame_files=source)


def export():
    protocol=read(ROOT/'artifacts/final_protocol.json')['configuration'];jobs=[]
    for label in protocol['unique_evaluations']:
        for seed in protocol['cohort']:
            case=read(ROOT/'outputs/final'/label/f'seed_{seed}.json')
            if not case['summary']['success']:
                jobs.append(dict(kind='failure',model=label,seed=seed,video=f'failures/{label}/seed_{seed}.mp4',
                    max_coverage=case['summary']['max_coverage'],final_coverage=case['summary']['final_coverage']))
    for seed in protocol['media']['paired_seeds']:
        jobs.append(dict(kind='paired',seed=seed,models=protocol['media']['paired_models'],video=f'paired/seed_{seed}.mp4'))
    completed=[];started=time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(encode_job,job) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            completed.append(future.result())
            if len(completed)%10==0 or len(completed)==len(jobs):
                progress=dict(completed=len(completed),total=len(jobs),elapsed_seconds=time.time()-started,
                              updated_unix=time.time(),source='saved same-run RGB only')
                save(ROOT/'final/video_progress.json',progress);print(progress,flush=True)
    completed.sort(key=lambda x:x['video'])
    manifest=dict(status='complete',same_run_raw_frames=True,policy_or_simulator_rerun=False,
        source_resolution=[96,96],fps=10,display_scale=4,encoder='/usr/bin/ffmpeg libx264',
        failure_videos=sum(x['kind']=='failure' for x in completed),paired_videos=sum(x['kind']=='paired' for x in completed),
        paired_selection='fixed seeds910000-910004, fixed D1/D3/D1C_last/D2_last; no outcome-based selection',
        selected_pipeline_aliases={'D1C':'D1','D2':'D1'},videos=completed)
    save(ROOT/'final/videos/manifest.json',manifest)
    with (ROOT/'final/videos/video_index.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['kind','model','seed','video','max_coverage','final_coverage','bytes','sha256'],extrasaction='ignore')
        writer.writeheader();writer.writerows(completed)
    archive=ROOT/'final/final_videos.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_STORED) as z:
        for file in sorted((ROOT/'final/videos').rglob('*')):
            if file.is_file():z.write(file,str(file.relative_to(ROOT/'final/videos')))
    manifest['archive']=dict(path=str(archive),bytes=archive.stat().st_size,sha256=sha(archive))
    save(ROOT/'final/video_export_complete.json',manifest)
    return manifest


if __name__=='__main__':export()
