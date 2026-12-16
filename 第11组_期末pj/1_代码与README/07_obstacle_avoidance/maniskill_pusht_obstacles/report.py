"""CPU-only statistics, portable models and videos from the original final frames."""
import csv
import math
import zipfile
import numpy as np
from common import ROOT,read,save,sha,now


def wilson(k,n):
    p=k/n;z=1.959963984540054;den=1+z*z/n
    mid=(p+z*z/(2*n))/den;radius=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [mid-radius,mid+radius]


def episode_metrics(meta,z):
    result=dict(meta['summary'])
    action=z['action'];motion=np.diff(z['state_pre'][:,14:17],axis=0)
    norms=np.linalg.norm(motion,axis=1)
    if len(motion)>1:
        cosine=np.einsum('ij,ij->i',motion[:-1],motion[1:])/(norms[:-1]*norms[1:]).clip(1e-12)
        reversals=int(((cosine<-.5)&(norms[:-1]>1e-4)&(norms[1:]>1e-4)).sum())
    else:reversals=0
    # Source31 state:7qpos+7qvel+7TCP pose+3goal xyz+7T pose.
    q=np.vstack([z['state_pre'][:1,27:31],z['state_post'][:,27:31]])
    yaw=np.arctan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1-2*(q[:,2]**2+q[:,3]**2))
    delta=np.diff(yaw);omega=np.arctan2(np.sin(delta),np.cos(delta))/.05
    cov=np.r_[meta['prefix_coverage'],z['coverage']]
    result.update(tcp_direction_reversals=reversals,
        command_total_variation_m=float(np.linalg.norm(np.diff(action*.1,axis=0),axis=1).sum()),
        coverage_cumulative_drop=float(np.maximum(0,-np.diff(cov)).sum()),
        estimated_T_angular_velocity_total_variation_rad_s=float(np.abs(np.diff(omega)).sum()),
        inference_mean_batch_ms=float(np.mean(meta['batch_inference_latencies_ms'])),
        inference_ms_per_environment_decision=float(np.mean(meta['batch_inference_latencies_ms']))/meta['inference_batch_size'],
        rollout_wall_seconds=meta['batch_wall_seconds'])
    for name in ['tcp_direction_reversals','command_total_variation_m','coverage_cumulative_drop','estimated_T_angular_velocity_total_variation_rad_s']:
        result[name+'_per100controls']=result[name]*100/result['steps']
    return result


def video(path,frames):
    import imageio.v2 as imageio
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():return
    temp=path.with_name(path.stem+'.tmp.mp4')
    imageio.mimwrite(temp,frames,fps=20,codec='libx264',quality=7,macro_block_size=1)
    temp.replace(path)


def export_models(catalog):
    import torch
    from safetensors.torch import save_file,load_file
    from state_act import StateACT
    from official_ppo import Agent
    exports=[]
    for row in catalog['models']:
        if row['alias_of']:
            exports.append(dict(label=row['label'],alias_of=row['alias_of']));continue
        path=ROOT/row['checkpoint'];assert sha(path)==row['checkpoint_sha256']
        checkpoint=torch.load(path,map_location='cpu',weights_only=False)
        if row['kind']=='act':
            weights=checkpoint['actor'];model=StateACT(checkpoint['statistics']).eval()
        else:
            weights=checkpoint['agent'] if 'agent' in checkpoint else checkpoint
            if row['label']=='PPO_official':
                from official_ppo import load_official
                model=load_official(path,43).eval();weights=model.state_dict()
            else:model=Agent(43).eval()
        model.load_state_dict(weights,strict=True)
        destination=ROOT/f'models/{row["label"]}/model.safetensors';destination.parent.mkdir(parents=True,exist_ok=True)
        tensors={k:v.detach().cpu().clone().contiguous() for k,v in weights.items()}
        save_file(tensors,str(destination))
        restored=load_file(str(destination));assert set(restored)==set(tensors)
        assert all(torch.equal(restored[k],v) for k,v in tensors.items())
        config=dict(label=row['label'],kind=row['kind'],observation_dimension=43,action_dimension=3,
            execution_horizon=row['execution_horizon'],chunk_length=50 if row['kind']=='act' else 1,
            parameters=sum(p.numel() for p in model.parameters()),source_checkpoint_sha256=row['checkpoint_sha256'],
            tensors_sha256=sha(destination),normalization='Stored state_mean/std and action_mean/std buffers for ACT; raw state for PPO',
            environment='PushTThreeCubes-v1 with frozen original translation-only IK; requires provided matching environment/controller')
        save(f'models/{row["label"]}/config.json',config)
        exports.append(dict(label=row['label'],model=str(destination.relative_to(ROOT)),sha256=sha(destination),config=f'models/{row["label"]}/config.json'))
        del model
    save('models/manifest.json',dict(models=exports,roundtrip_tensor_equality=True,exported_beijing=now()))


def main():
    assert read('evaluation/final_complete.json')['status']=='complete'
    config=read('artifacts/final_protocol.json');catalog=read('artifacts/final_model_catalog.json')
    assert sha(ROOT/'artifacts/final_model_catalog.json')==read('artifacts/final_test_unseal.json')['catalog_sha256']
    rng=np.random.default_rng(config['bootstrap_seed']);indices=rng.integers(0,100,(config['bootstrap_repetitions'],100))
    metrics={};rows=[];videos=[];raw=[]
    canonical=[r for r in catalog['models'] if not r['alias_of']]
    for row in canonical:
        label=row['label'];records=[]
        for entry in read(f'evaluation/{label}/complete.json')['entries']:
            assert sha(ROOT/entry['arrays'])==entry['sha256'] and sha(ROOT/entry['metadata'])==entry['metadata_sha256']
            meta=read(entry['metadata'])
            with np.load(ROOT/entry['arrays']) as z:
                assert np.array_equal(z['state_pre'][1:],z['state_post'][:-1])
                assert np.array_equal(z['physics_pre'][1:],z['physics_post'][:-1])
                assert np.array_equal(z['images_pre'][1:],z['images_post'][:-1])
                m=episode_metrics(meta,z);m['canonical']=label;records.append(m);raw.append(entry)
                if not m['success'] or m['seed']<2390005:
                    name=f'videos/{label}/seed_{m["seed"]}.mp4'
                    video(ROOT/name,np.concatenate([z['images_pre'][:1],z['images_post']],axis=0))
                    videos.append(dict(label=label,seed=m['seed'],path=name,sha256=sha(ROOT/name),
                        original_arrays=entry['arrays'],raw_sha256=entry['sha256'],same_run=True,re_simulated=False,
                        reason='failure' if not m['success'] else 'fixed_first5'))
            save('evaluation/video_progress.json',dict(completed=len(videos),current_label=label,current_seed=entry['seed'],updated_beijing=now()))
        records.sort(key=lambda r:r['seed']);assert [r['seed'] for r in records]==config['seeds']
        metrics[label]=records
    keys=[k for k in next(iter(metrics.values()))[0] if k not in ['seed','canonical']]
    aggregate={}
    for row in catalog['models']:
        label=row['label'];records=metrics[row['canonical']];result={}
        for key in keys:
            values=np.asarray([m[key] for m in records],dtype=np.float64)
            interval=wilson(int(values.sum()),100) if key in ['success','collision','robot_collision','tee_collision','timeout'] else np.quantile(values[indices].mean(1),[.025,.975]).tolist()
            result[key]=dict(mean=float(values.mean()),ci95=interval)
        aggregate[label]=dict(canonical=row['canonical'],alias_of=row['alias_of'],n=100,metrics=result)
        rows.append(dict(label=label,canonical=row['canonical'],alias_of=row['alias_of'] or '',**{k:v['mean'] for k,v in result.items()}))
    pairs=[('PPO_obstacle','PPO_official'),('ACT_transfer','ACT_official'),('ACT_transfer_corrected','ACT_official_corrected'),
        ('ACT_official_corrected','ACT_official'),('ACT_transfer_corrected','ACT_transfer')]
    paired={}
    mapping={r['label']:r['canonical'] for r in catalog['models']}
    for a,b in pairs:
        out={}
        for key in keys:
            difference=np.asarray([r[key] for r in metrics[mapping[a]]])-np.asarray([r[key] for r in metrics[mapping[b]]])
            out[key]=dict(mean=float(difference.mean()),ci95=np.quantile(difference[indices].mean(1),[.025,.975]).tolist())
        paired[a+' minus '+b]=dict(metrics=out,identical_actor=bool(mapping[a]==mapping[b]))
    stats=dict(status='complete',models=aggregate,paired=paired,bootstrap_repetitions=config['bootstrap_repetitions'],
        bootstrap_seed=config['bootstrap_seed'],unit='Common initial physical layout; paired original same-run trajectories',
        success_intervals='Wilson95%',mean_and_difference_intervals='10000 paired layout bootstrap95%; shared resampling indices',
        training_seed_uncertainty_included=False,multiple_comparisons_confirmatory=False,
        metric_definitions=config['metrics'],same_initial_physics_and_RGB=read('evaluation/final_complete.json')['same_initial_observation_physics_RGB'],
        generated_beijing=now())
    save('artifacts/final_statistics.json',stats)
    (ROOT/'evaluation/comparison.csv').parent.mkdir(exist_ok=True)
    with (ROOT/'evaluation/comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    episode_rows=[r for records in metrics.values() for r in records]
    with (ROOT/'evaluation/canonical_episodes.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(episode_rows[0]));w.writeheader();w.writerows(episode_rows)
    save('videos/manifest.json',dict(videos=videos,all_failures_and_first5_per_canonical=True,from_original_frames_only=True))
    export_models(catalog)
    lines=['# ManiSkill 三方块推T：官方资源与非官方ACT初始化对照','',f'生成时间：{now()}。所有最终模型先冻结，再运行2390000–2390099共同100个独立布局。',
        '', '成功要求：150控制步内T覆盖率达到90%，且此前机器人任何连杆或T均未接触三块障碍。',
        '', '|策略|成功率（Wilson95%）|碰撞率|平均最大覆盖率|平均最终覆盖率|', '|---|---:|---:|---:|---:|']
    for row in rows:
        a=aggregate[row['label']]['metrics'];p=a['success'];lo,hi=p['ci95']
        lines.append(f'|{row["label"]}|{p["mean"]:.1%} [{lo:.1%}, {hi:.1%}]|{a["collision"]["mean"]:.1%}|{a["maximum_coverage"]["mean"]:.4f}|{a["terminal_coverage"]["mean"]:.4f}|')
    lines+=['','四震荡指标、每100控制步指标、模型推理批次耗时、逐回合结果及完整配对区间见 final_statistics.json 和 comparison.csv。动作总变化量单位为米；角速度由同次T角度差分估计，单位rad/s，累计值受回合长度影响。','',
        '官方PPO是用户指定的公开预训练模型；原任务31维观测扩展到43维，新障碍输入列从零开始，未训练参考保留原策略。ACT_official使用官方状态ACT计算结构随机初始化，并无官方预训练ACT权重。ACT_transfer在完全相同的结构、状态、示范数据、预算和选模规则下，仅迁移用户非官方RGB-ACT中兼容的Transformer/CVAE张量；图像骨干和原2维状态/动作接口不迁移。',
        '', '这是状态策略实验，演员读取43维仿真状态，包含机器人、T和障碍几何；不能称纯RGB部署结果。此前MuJoCo xArm7避障到达任务的成功率只作背景，不能直接与本次Panda-stick推T比较。',
        '', '官方PPO原训练版本的三维平移Jacobian逆解已按固定上游源码恢复，并通过目标关节值误差为0的接口审计；当前运行仍为ManiSkill3.0.1/SAPIEN3.0.3，不声称整个引擎与旧版本逐位相同。无障碍接入100回合：曾达成功93%、末态成功72%，不是本次三障碍结果。',
        '', '初次PPO执行在2,097,152环境步处因验证模式实现错误中止，原源码、日志、权重及配置均保存在artifacts/implementation_revision0。随后修复物理张量模式、重置时TCP缓存、配对场景缓存和存盘；奖励、20,971,520步预算、学习超参数及成功门槛不变。失败尝试的额外计算单列，不能称无中断训练。旧三方块67.5%基线受过期位姿缓存影响，不参与本次结论。',
        '', '纠正示范均来自实际ACT失败父轨迹访问的状态，重放同批命令并核对完整物理状态后，执行一条连续教师轨迹；未来填充损失屏蔽、按父轨迹采样，归一化仅拟合原教师训练集。纠正阶段还增加5000更新，因此不能把全部差异都归因于纠正数据。质量失败会停止流程，未降低门槛。',
        '', '单训练种子42，仅作探索性比较。区间反映这100个布局的不确定性，不估计训练种子方差，也不作多重比较的确认性结论。最终结果不再用于选模；相同演员的别名共享同次原始结果，零差区间表示身份相同。',
        '', '可复查路径：models/manifest.json（部署权重）、artifacts/final_model_catalog.json（冻结来源SHA）、evaluation/<canonical>/seed_239xxxx.npz/.json（同次原始帧/物理状态/命令）、videos/manifest.json（失败与固定首5回合视频）。']
    (ROOT/'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    with zipfile.ZipFile(ROOT/'evaluation/final_videos.zip','w',compression=zipfile.ZIP_STORED) as f:
        for entry in videos:f.write(ROOT/entry['path'],entry['path'])
        f.write(ROOT/'videos/manifest.json','videos/manifest.json')
    deliverables=['FINAL_REPORT.md','evaluation/comparison.csv','evaluation/canonical_episodes.csv','artifacts/final_statistics.json',
        'evaluation/final_videos.zip','videos/manifest.json','models/manifest.json']
    save('artifacts/final_deliverable_manifest.json',dict(files={p:sha(ROOT/p) for p in deliverables},raw_final_episodes=raw,models=read('models/manifest.json')))
    save('artifacts/final_summary.json',dict(status='complete',registered_training_tasks=5,
        training_results={label:read(f'runs/{label}/train_complete.json') for label in ['ppo','ACT_official','ACT_transfer','ACT_official_corrected','ACT_transfer_corrected']},
        actual_final_episodes=read('evaluation/final_complete.json')['actual_episodes'],statistics='artifacts/final_statistics.json',report='FINAL_REPORT.md',
        deliverable_manifest='artifacts/final_deliverable_manifest.json',extra_aborted_PPO_environment_steps=2097152,completed_beijing=now()))
    print('Final report, models and original-frame videos complete',flush=True)


if __name__=='__main__':main()
