"""Paired independent-layout statistics and videos from the same recorded frames."""
import csv,json,math,zipfile
import numpy as np
import imageio.v2 as imageio
import cv2
from common import ROOT,read,save,sha,verify,beijing


def wilson(a):
    n=len(a);p=float(np.mean(a));z=1.959963984540054;d=1+z*z/n
    c=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [max(0,c-h),min(1,c+h)]


def main():
    verify();catalog=read(ROOT/'artifacts/frozen_models.json');seeds=read(ROOT/'artifacts/protocol.json')['final_layout_seeds'];records={};stats={}
    idx=np.random.default_rng(20261116).integers(0,50,(10000,50));initial={};firstframes={};video_entries=[]
    for label,item in catalog['models'].items():
        canonical=item.get('alias_of',label);folder=ROOT/'evaluation'/canonical
        assert read(folder/'complete.json')['n']==50;cases=[]
        for seed in seeds:
            c=read(folder/f'seed_{seed}.json');assert c['layout_sha256']==sha(ROOT/'layouts/final'/f'seed_{seed}.json')
            with np.load(folder/f'seed_{seed}.npz') as z:
                pre=z['images_pre'];post=z['images_post'];assert np.array_equal(pre[1:],post[:-1])
                if seed in initial:assert initial[seed]==c['initial_qpos'] and np.array_equal(firstframes[seed],pre[0])
                else:initial[seed]=c['initial_qpos'];firstframes[seed]=pre[0].copy()
            assert all(c['trace'][i]['pre_state']==c['trace'][i-1]['post_state'] for i in range(1,len(c['trace'])))
            cases.append(c)
        records[label]=cases;values={k:np.asarray([c['summary'][k] for c in cases],float) for k in cases[0]['summary'] if k!='seed'}
        stats[label]=dict(n=50,mean={k:float(v.mean()) for k,v in values.items()},ci95={k:(wilson(v) if k in ['success','collision','obstacle_collision','self_collision'] else np.quantile(v[idx].mean(1),[.025,.975]).tolist()) for k,v in values.items()},alias_of=item.get('alias_of'))
    contrasts={}
    for key in stats['base']['mean']:
        delta=np.asarray([f['summary'][key]-b['summary'][key] for b,f in zip(records['base'],records['finetune'])],float)
        contrasts[key]=dict(mean=float(delta.mean()),ci95=np.quantile(delta[idx].mean(1),[.025,.975]).tolist())
    save(ROOT/'artifacts/final_statistics.json',dict(results=stats,paired_difference_finetune_minus_base=contrasts,bootstrap_draws=10000,bootstrap_seed=20261116,
        same_initial_qpos_and_RGB=True,raw_frames_and_state_continuity=True,single_training_seed=True,exploratory=True))
    vd=ROOT/'videos';vd.mkdir(exist_ok=True)
    def write_video(label,seed):
        canonical=catalog['models'][label].get('alias_of',label);p=vd/f'{label}_{seed}.mp4'
        if p.exists():return p
        c=read(ROOT/'evaluation'/canonical/f'seed_{seed}.json')
        with np.load(ROOT/'evaluation'/canonical/f'seed_{seed}.npz') as z:
            with imageio.get_writer(p,fps=20,codec='libx264',macro_block_size=1,ffmpeg_log_level='error') as writer:
                for t,images in enumerate(z['images_pre']):
                    frame=np.concatenate(list(images),axis=1).copy();cv2.putText(frame,f'{label} {seed} t={t}',(3,12),cv2.FONT_HERSHEY_SIMPLEX,.32,(255,255,255),1)
                    writer.append_data(frame)
        return p
    total=sum(sum(not c['summary']['success'] or c['summary']['seed'] in seeds[:5] for c in records[label]) for label in records)
    for label,cases in records.items():
        for c in cases:
            seed=c['summary']['seed']
            if c['summary']['success'] and seed not in seeds[:5]:continue
            p=write_video(label,seed);video_entries.append(dict(label=label,seed=seed,success=c['summary']['success'],path=str(p),sha256=sha(p)))
            save(ROOT/'artifacts/video_progress.json',dict(completed=len(video_entries),total=total,updated_beijing=beijing()))
    for meta in read(ROOT/'data/obstacle_train/manifest.json')['accepted'][:3]:
        seed=meta['seed'];path=vd/f'expert_{seed}.mp4';source=ROOT/'data/obstacle_train'/f'seed_{seed}.npz'
        if not path.exists():
            with np.load(source) as z:
                with imageio.get_writer(path,fps=20,codec='libx264',macro_block_size=1,ffmpeg_log_level='error') as writer:
                    for t,images in enumerate(z['images']):
                        frame=np.concatenate(list(images),axis=1).copy();cv2.putText(frame,f'Oracle teacher {seed} t={t}',(3,12),cv2.FONT_HERSHEY_SIMPLEX,.32,(255,255,255),1);writer.append_data(frame)
        video_entries.append(dict(label='Oracle_teacher_reference',seed=seed,success=True,path=str(path),sha256=sha(path),source_raw_sha256=sha(source),not_a_visual_policy_result=True))
    save(vd/'manifest.json',dict(videos=video_entries,source='same-run images_pre or expert images; no actor or simulator rerun',fps=20))
    with zipfile.ZipFile(ROOT/'final_videos.zip','w',zipfile.ZIP_STORED) as z:
        for p in sorted(vd.glob('*')):z.write(p,p.relative_to(ROOT))
    fields=['model']+list(stats['base']['mean'])
    with (ROOT/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for label,r in stats.items():w.writerow(dict(model=label,**r['mean']))
    lines=['# xArm7 ACT三方块避障独立布局评测','',f'完成时间：{beijing()}。物理GPU2；训练种子42。','',
        '初始化来自用户指定shashuo0104/act-pusht，固定revision83ebfe795dc05ecf493aa202734ddd73e835bb3f。该策略原为二维PushT，迁移226个核心张量、重建8个接口张量；不是现成xArm7策略。',
        '机器人采用官方MuJoCo Menagerie xArm7完整碰撞网格。三个10cm固定立方障碍在三维工作空间随机位置/朝向；至少一个阻断直接关节插值路径。不是抓取任务，目标是无碰撞到达命令的3D目标点。','',
        '|模型|成功率|碰撞率|最终位置误差m|平均步数|推理ms/次|','|---|---:|---:|---:|---:|---:|']
    for label,r in stats.items():
        m=r['mean'];lines.append(f"|{label}|{m['success']:.1%}|{m['collision']:.1%}|{m['final_position_error_m']:.4f}|{m['steps']:.1f}|{m['mean_inference_ms']:.2f}|")
    lines+=['','成功率Wilson95%，其他均值和差值按50个共同独立布局bootstrap10000次。完整区间见artifacts/final_statistics.json。单训练种子，仅探索性；额外微调更新数与障碍数据同时变化，不将收益全部归于数据本身。',
        '','base为迁移初始化后经无障碍控制适配的模型；finetune再使用合格三方块连续示范。两者都只读当前双RGB、7关节位置/速度和命令目标，未读取障碍真值或回退到专家。归一化只拟合base_train并固定复用。未来padding屏蔽损失。',
        '',f'同次原始帧与动作：{ROOT}/evaluation/<模型>/seed_130xxxx.json/.npz。',f'模型清单：{ROOT}/artifacts/frozen_models.json。',f'失败及固定前5布局视频：{ROOT}/videos；压缩包final_videos.zip。',
        '','如finetune选模保留step0父模型，catalog会明确alias，结果不作为独立策略重复证据。全部最终布局均未用于训练、归一化或选模。未用最终结果调参或更换模型。']
    (ROOT/'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save(ROOT/'artifacts/final_summary.json',dict(status='complete',results=stats,paired_differences=contrasts,video_count=len(video_entries),video_zip_sha256=sha(ROOT/'final_videos.zip'),models=catalog,
        protocol_sha256=sha(ROOT/'artifacts/protocol.json'),report=str(ROOT/'FINAL_REPORT.md'),completed_beijing=beijing()))


if __name__=='__main__':main()
