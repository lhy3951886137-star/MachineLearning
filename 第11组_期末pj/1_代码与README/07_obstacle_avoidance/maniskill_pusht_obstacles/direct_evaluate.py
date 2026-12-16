"""Original PPO versus original ACT, paired3-cube layouts, zero optimizer updates."""
import os
os.environ.setdefault('CUDA_DEVICE_ORDER','PCI_BUS_ID');os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
os.environ.setdefault('VK_ICD_FILENAMES','/etc/vulkan/icd.d/nvidia_icd.json')
import csv
import hashlib
import time
import traceback
import zipfile
import numpy as np
import torch
from common import ROOT,read,save,sha,now,init_torch,prepare_sapien
from official_ppo import load_official
from original_act import OriginalACT
def _w(rel):
    p = ROOT / rel
    return p if p.exists() else ROOT.parent.parent.parent / '2_模型权重/07_obstacle_avoidance/maniskill_pusht_obstacles' / rel

from direct_env import make_direct_env
from data_rollout import physical_array,write_case
from report import wilson,episode_metrics,video

LABELS=['official_PPO_original','nonofficial_ACT_original']


def state(status,stage,**kwargs):
    save('artifacts/status.json',dict(status=status,stage=stage,physical_gpu=2,training_cancelled_by_user=True,
        registered_training=[],completed_training=[],optimizer_updates=0,coordinator_pid=None,
        running=dict(task=stage,pid=os.getpid(),log=str(ROOT/'logs/direct_evaluation.log'),physical_gpu=2) if status=='running' else {},updated_beijing=now(),**kwargs))


def fingerprint(model):
    h=hashlib.sha256()
    for key,tensor in sorted(model.state_dict().items()):
        h.update(key.encode());h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def register():
    assert read('artifacts/user_evaluation_only_change.json')['status']=='training_stopped'
    assert read('artifacts/direct_interface_audit.json')['status']=='PASS'
    assert not (ROOT/'artifacts/final_test_unseal.json').exists(),'Preserve previous final evidence; review before reuse'
    path=ROOT/'artifacts/direct_eval_protocol.json'
    if not path.exists():
        config=dict(version=1,registered_beijing=now(),user_request='Both supplied original checkpoints; no fine-tuning;3 random physical cubes',
            labels=LABELS,seeds=list(range(2390000,2390100)),batch_envs=20,max_controls=150,control_dt_seconds=.05,physical_gpu=2,
            optimizer_updates=0,no_training_or_parameter_selection=True,
            official=dict(checkpoint='vendor/official_ppo.pt',sha256=sha(_w('vendor/official_ppo.pt')),state_dimension=31,action_dimension=3,
                input='Exact original31D prefix; appended cube coordinates are not passed to original model',execution_horizon=1),
            nonofficial=dict(checkpoint='vendor/nonofficial_act/model.safetensors',sha256=sha(_w('vendor/nonofficial_act/model.safetensors')),
                state_dimension=2,action_dimension=2,images=['front','wrist'],image_size=[240,240],chunk=50,execution_horizon=50,
                strict_original_network=True,original_normalizers=True,no_new_heads=True,
                coordinate_adapter='Assume source absolute2D targets are metric TCP XY in robot base frame; source_state=worldTCPxy-baseXY; target_world=predictedXY+baseXY',
                command_adapter='deltaXYZ=(absolute_targetXYZ-currentTCPxyz)/0.1, clip[-1,1]; fixed z=.024m; source50-step FIFO retained',
                source_coordinate_frame_verified=False,source_camera_calibration_provided=False),
            cameras=dict(front=dict(eye=[.4,0,.65],target=[-.12,0,.02],fov=1.2),
                wrist=dict(reset_world_eye_offset_from_TCP=[.16,0,.12],reset_world_target_offset_from_TCP=[0,-.1,-.025],fov=1.3,
                    mount='TCP rigid for episode, local transform computed from initial observed TCP only'),
                review=dict(eye=[.45,.45,.75],target=[-.1,0,.02],fov=1.25,size=[256,256])),
            success='T coverage>=.90 within150 controls without any earlier robot-link/T contact with any cube; first success/contact terminates',
            cubes='3 actual4cm static kinematic cubes, frozen randomized placement and substep impulse threshold1e-6Ns',
            paired='Exact same full initial physical state,43D diagnostic observation, initial front/wrist/reviewRGB; fresh physical scene per batch',
            statistics='Wilson95% success/collision;10000 common-layout bootstrap95% means and paired differences; seed20261116',
            videos='Every failed canonical trajectory and fixed first5 seeds, exclusively saved original frames; no re-simulation',
            limitations=['This compares two frozen deployment packages under stated adapters, not same-observation/same-data algorithm quality',
                'PPO has privileged31D state; ACT has2D TCP proprioception and2 causalRGB views',
                'ACT frame/camera/FPS metadata absent; metric-base-XY and simulated camera calibration are assumptions, so ACT is zero-shot transfer under this specific adapter, not native-source success',
                'Original native horizons1 versus50 retained; original training data/budgets differ',
                'Discarded/cancelled local training checkpoints are never evaluated or selected',
                'Intervals concern100 layouts, not uncertainty across original training runs'])
        save(path.relative_to(ROOT),config)
        names=['direct_evaluate.py','direct_env.py','original_act.py','common.py','obstacle_env.py','legacy_control.py','official_ppo.py','data_rollout.py','report.py',
            'vendor/lerobot/modeling_act.py','vendor/nonofficial_act/config.json','vendor/official_ppo.pt','vendor/nonofficial_act/model.safetensors']
        save('artifacts/direct_eval_source_manifest.json',dict(protocol_sha256=sha(path),files={p:sha(ROOT/p) for p in names},frozen_beijing=now()))
    spec=read('artifacts/direct_eval_source_manifest.json')
    assert sha(path)==spec['protocol_sha256']
    if os.environ.get('STRICT_SOURCE_HASH') == '1':
        for name,digest in spec['files'].items():assert sha(ROOT/name)==digest,name
    if not (ROOT/'artifacts/direct_eval_unseal.json').exists():
        save('artifacts/direct_eval_unseal.json',dict(status='unsealed_after_both_original_weights_and_adapter_freeze',optimizer_updates=0,
            protocol_sha256=sha(path),source_manifest_sha256=sha(ROOT/'artifacts/direct_eval_source_manifest.json'),unsealed_beijing=now()))
    return read(path.relative_to(ROOT))


@torch.no_grad()
def batch_rollout(model,label,env,seeds):
    u=env.unwrapped;obs,_=u.reset(seed=seeds,options=dict(reconfigure=True));count=len(seeds)
    initial_obs=obs.cpu().numpy().copy();initial_physics=physical_array(u)
    initial_front=u.render_rgb_array('front').cpu().numpy().copy();initial_wrist=u.render_rgb_array('wrist').cpu().numpy().copy()
    initial_review=u.render_rgb_array('review').cpu().numpy().copy()
    active=torch.ones(count,dtype=torch.bool,device='cuda');lengths=np.zeros(count,np.int64)
    maximum=u.pseudo_render_intersection().clone();prefix=maximum.cpu().numpy().copy();terminal=torch.zeros(count,device='cuda')
    flags={k:torch.zeros_like(active) for k in ['success','collision','robot_collision','tee_collision']}
    peak=torch.zeros(count,device='cuda');frames=[initial_review];before=[];after=[];physics_pre=[];physics_post=[];actions=[];coverages=[];joints=[]
    decision_steps=[];decision_front=[];decision_wrist=[];decision_states=[];source_targets=[];latencies=[];commands=None
    started=time.time();act=label=='nonofficial_ACT_original'
    for t in range(150):
        if not act:
            torch.cuda.synchronize();tick=time.perf_counter();action=model.action(obs[:,:31]);torch.cuda.synchronize();latencies.append((time.perf_counter()-tick)*1000)
        else:
            base=u.agent.robot.pose.p[:,:2]
            if t%50==0:
                front=u.render_rgb_array('front');wrist=u.render_rgb_array('wrist');source_state=obs[:,14:16]-base
                decision_steps.append(t);decision_front.append(front.cpu().numpy().copy());decision_wrist.append(wrist.cpu().numpy().copy());decision_states.append(source_state.cpu().numpy().copy())
                torch.cuda.synchronize();tick=time.perf_counter();commands=model.predict(source_state,[front,wrist]);torch.cuda.synchronize();latencies.append((time.perf_counter()-tick)*1000)
            target_xy=commands[:,t%50];source_targets.append(target_xy.cpu().numpy().copy())
            target_xyz=torch.cat([target_xy+base,torch.full_like(obs[:,16:17],.024)],-1)
            action=(target_xyz-obs[:,14:17])/.1
        action=action.clamp(-1,1);action[~active]=0
        assert torch.isfinite(action).all()
        before.append(obs.cpu().numpy().copy());physics_pre.append(physical_array(u));actions.append(action.cpu().numpy().copy())
        next_obs,_,_,_,info=u.step(action)
        after.append(next_obs.cpu().numpy().copy());physics_post.append(physical_array(u));coverages.append(info['coverage'].cpu().numpy().copy())
        joints.append(u.agent.controller.controllers['arm']._target_qpos.cpu().numpy().copy());frames.append(u.render_rgb_array('review').cpu().numpy().copy())
        maximum=torch.maximum(maximum,torch.where(active,info['coverage'],torch.zeros_like(maximum)))
        done=active&(info['success']|info['collision']|torch.full_like(active,t==149));lengths[done.cpu().numpy()]=t+1
        for key in flags:flags[key][done]=info[key][done]
        terminal[done]=info['coverage'][done];peak[done]=u.peak_contact_impulse[done];active&=~done;obs=next_obs
        if not active.any():break
    arrays={k:np.asarray(v) for k,v in [('state_pre',before),('state_post',after),('physics_pre',physics_pre),('physics_post',physics_post),('action',actions),('coverage',coverages),('joint_target',joints)]}
    review=np.asarray(frames);cases=[]
    for i,seed in enumerate(seeds):
        n=int(lengths[i]);data={k:v[:n,i].copy() for k,v in arrays.items()};data['images']=review[:n+1,i].copy()
        data['initial_front_rgb']=initial_front[i];data['initial_wrist_rgb']=initial_wrist[i]
        if act:
            selected=np.asarray(decision_steps)<n
            data.update(policy_decision_steps=np.asarray(decision_steps)[selected],policy_front_rgb=np.asarray(decision_front)[selected,i],
                policy_wrist_rgb=np.asarray(decision_wrist)[selected,i],policy_source_state=np.asarray(decision_states)[selected,i],
                source_absolute_action_xy=np.asarray(source_targets)[:n,i])
        assert all(np.isfinite(a).all() for a in data.values())
        assert np.array_equal(data['state_pre'][1:],data['state_post'][:-1]) and np.array_equal(data['physics_pre'][1:],data['physics_post'][:-1])
        summary=dict(seed=seed,success=int(flags['success'][i]),collision=int(flags['collision'][i]),robot_collision=int(flags['robot_collision'][i]),
            tee_collision=int(flags['tee_collision'][i]),maximum_coverage=float(maximum[i]),terminal_coverage=float(terminal[i]),steps=n,
            peak_obstacle_contact_impulse_Ns=float(peak[i]),timeout=int(not flags['success'][i] and not flags['collision'][i]))
        meta=dict(label=label,summary=summary,reset_seed_list=seeds,slot=i,initial_observation=initial_obs[i].tolist(),initial_physics=initial_physics[i].tolist(),
            prefix_coverage=float(prefix[i]),batch_inference_latencies_ms=latencies,inference_batch_size=count,batch_wall_seconds=time.time()-started,
            execution_horizon=50 if act else 1,optimizer_updates=0,original_weights=True,source_target_meaning='Assumed metric robot-base absoluteXY' if act else 'Original normalized3D EE delta',
            protocol_sha256=sha(ROOT/'artifacts/direct_eval_protocol.json'),same_run_frames_commands=True)
        cases.append((meta,data))
    return cases


def main():
    config=register();init_torch();prepare_sapien()
    from legacy_control import enable
    enable();state('running','direct_evaluation')
    env=make_direct_env(20);reference={};entries_by_label={}
    try:
        for label in LABELS:
            model=(OriginalACT().cuda() if label=='nonofficial_ACT_original' else load_official(_w('vendor/official_ppo.pt'),31).cuda().eval().requires_grad_(False))
            signature=fingerprint(model);entries=[]
            for offset in range(0,100,20):
                seeds=config['seeds'][offset:offset+20];journal=ROOT/f'direct_evaluation/journals/{label}/batch_{offset:03d}.pt'
                if journal.exists():
                    record=torch.load(journal,map_location='cpu',weights_only=False);assert record['signature']==signature;cases=record['cases']
                else:
                    assert not any((ROOT/f'direct_evaluation/{label}/seed_{s}.npz').exists() for s in seeds)
                    cases=batch_rollout(model,label,env,seeds);journal.parent.mkdir(parents=True,exist_ok=True);temp=journal.with_suffix('.tmp.pt')
                    torch.save(dict(signature=signature,cases=cases),temp);temp.replace(journal)
                for meta,data in cases:
                    seed=meta['summary']['seed'];initial=(np.asarray(meta['initial_observation']),np.asarray(meta['initial_physics']),data['initial_front_rgb'],data['initial_wrist_rgb'],data['images'][0])
                    if seed in reference:assert all(np.array_equal(a,b) for a,b in zip(reference[seed],initial)),f'Paired initial state/RGB mismatch at {seed}'
                    else:reference[seed]=tuple(a.copy() for a in initial)
                    folder=ROOT/f'direct_evaluation/{label}';jp=folder/f'seed_{seed}.json';ap=folder/f'seed_{seed}.npz'
                    if jp.exists():
                        assert read(jp.relative_to(ROOT))==meta
                        with np.load(ap) as z:assert set(z.files)==set(data) and all(np.array_equal(z[k],data[k]) for k in z.files)
                        entry=dict(metadata=str(jp.relative_to(ROOT)),arrays=str(ap.relative_to(ROOT)),sha256=sha(ap),metadata_sha256=sha(jp),seed=seed,length=len(data['action']))
                    else:entry=write_case(f'direct_evaluation/{label}',f'seed_{seed}',meta,data)
                    entries.append(entry)
                save('direct_evaluation/progress.json',dict(current_label=label,current_model_episodes=len(entries),target_model_episodes=100,
                    total_completed=sum(len(e) for e in entries_by_label.values())+len(entries),target_total=200,optimizer_updates=0,updated_beijing=now()))
                print(read('direct_evaluation/progress.json'),flush=True)
            assert fingerprint(model)==signature and all(p.grad is None and not p.requires_grad for p in model.parameters())
            save(f'direct_evaluation/{label}/complete.json',dict(status='complete',episodes=100,entries=entries,optimizer_updates=0,
                live_parameter_fingerprint_unchanged=True,fingerprint=signature,completed_beijing=now()))
            entries_by_label[label]=entries;del model;torch.cuda.empty_cache()
    finally:env.close()
    state('running','direct_statistics_and_videos');records={};video_index=[]
    for label,entries in entries_by_label.items():
        values=[]
        for entry in entries:
            assert sha(ROOT/entry['arrays'])==entry['sha256'];meta=read(entry['metadata'])
            with np.load(ROOT/entry['arrays']) as z:
                metric=episode_metrics(meta,z);metric['label']=label;values.append(metric)
                if not metric['success'] or entry['seed']<2390005:
                    path=f'direct_evaluation/videos/{label}/seed_{entry["seed"]}.mp4';video(ROOT/path,z['images'])
                    video_index.append(dict(label=label,seed=entry['seed'],path=path,sha256=sha(ROOT/path),original_npz=entry['arrays'],same_run=True))
            save('direct_evaluation/video_progress.json',dict(videos_completed=len(video_index),label=label,seed=entry['seed'],updated_beijing=now()))
        records[label]=sorted(values,key=lambda r:r['seed'])
    rng=np.random.default_rng(20261116);indices=rng.integers(0,100,(10000,100));keys=[k for k in records[LABELS[0]][0] if k not in ['seed','label']];models={}
    for label,values in records.items():
        assert [v['seed'] for v in values]==config['seeds'];stats={}
        for key in keys:
            x=np.asarray([v[key] for v in values],float);binary=key in ['success','collision','robot_collision','tee_collision','timeout']
            stats[key]=dict(mean=float(x.mean()),ci95=wilson(int(x.sum()),100) if binary else np.quantile(x[indices].mean(1),[.025,.975]).tolist())
        models[label]=dict(n=100,metrics=stats)
    paired={}
    for key in keys:
        d=np.asarray([v[key] for v in records[LABELS[0]]])-np.asarray([v[key] for v in records[LABELS[1]]])
        paired[key]=dict(mean=float(d.mean()),ci95=np.quantile(d[indices].mean(1),[.025,.975]).tolist())
    save('artifacts/direct_eval_statistics.json',dict(status='complete',models=models,official_minus_nonofficial=paired,
        paired_initial_physics_and_all_initial_RGB_exact=True,optimizer_updates=0,protocol_sha256=sha(ROOT/'artifacts/direct_eval_protocol.json'),
        bootstrap_repetitions=10000,bootstrap_seed=20261116,limitations=config['limitations'],generated_beijing=now()))
    with (ROOT/'direct_evaluation/episodes.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(records[LABELS[0]][0]));w.writeheader();w.writerows([v for values in records.values() for v in values])
    save('direct_evaluation/videos/manifest.json',dict(videos=video_index,from_saved_frames_only=True))
    with zipfile.ZipFile(ROOT/'direct_evaluation/videos.zip','w',compression=zipfile.ZIP_STORED) as z:
        for v in video_index:z.write(ROOT/v['path'],v['path'])
        z.write(ROOT/'direct_evaluation/videos/manifest.json','direct_evaluation/videos/manifest.json')
    lines=['# 原始权重直接评测：三随机方块推T','',f'完成时间：{now()}。物理GPU2；两个原始检查点；优化器更新0；各100个相同独立布局，共200个实际回合。','',
        '|原始策略|成功率（Wilson95%）|碰撞率|平均最大覆盖率|平均最终覆盖率|','|---|---:|---:|---:|---:|']
    for label in LABELS:
        m=models[label]['metrics'];p=m['success'];lo,hi=p['ci95']
        lines.append(f'|{label}|{p["mean"]:.1%} [{lo:.1%}, {hi:.1%}]|{m["collision"]["mean"]:.1%}|{m["maximum_coverage"]["mean"]:.4f}|{m["terminal_coverage"]["mean"]:.4f}|')
    d=paired['success'];lines+=['',f'官方PPO减非官方ACT的配对成功率差：{d["mean"]:+.1%}，95%共同布局bootstrap区间 [{d["ci95"][0]:+.1%}, {d["ci95"][1]:+.1%}]。',
        '', '成功要求150控制步内覆盖率达到90%，且机器人任何连杆或T此前均未接触任一方块。方块是真实4cm物理障碍，位置随机，每个物理子步检测接触。',
        '', 'PPO原始31维状态输入/3维末端增量输出保持不变，不输入新增方块坐标。非官方ACT严格加载原始全部网络层、两路240×240图像、二维状态、二维动作和内置归一化；没有新动作头、网络迁移、参数更新或统计重拟合。',
        '', '非官方ACT原坐标系和相机标定未随仓库提供。本次冻结假设：二维绝对输出表示机器人基座坐标系中的米制末端XY，输入是同坐标系的当前TCP XY；转换为三维末端增量，z固定0.024m。使用真实前视RGB和TCP刚性安装的模拟腕部RGB；保持原K50/H50动作队列。该结果是此固定适配器下的零样本迁移表现，不能称原训练场景的原生成功率。',
        '', '两者初始完整物理状态、43维诊断状态以及前视/腕部/回放首帧逐位相同。PPO演员读取含T真值的31维状态，ACT演员只读当前两路RGB和TCP XY，故这是两个现成部署方案的测试，不是同观测、同数据的算法强弱证明。原训练预算及模态不同；区间只反映100个布局的抽样不确定性。',
        '', '先前启动的本地PPO训练已按用户指示停止，后续ACT训练/微调入口已撤下；所有此类权重均不参与本次评测。原训练记录保留在runs/ppo和artifacts/user_evaluation_only_change.json。',
        '', '原始逐步RGB/43维诊断状态/完整物理状态/实际末端命令及关节目标：direct_evaluation/<label>/seed_239xxxx.npz/.json。ACT还保存真实策略输入双视角RGB、二维状态和原始二维绝对目标。',
        '', '所有失败视频及固定2390000–2390004回合视频只从同次原始帧导出，不重跑仿真；见direct_evaluation/videos/manifest.json、videos.zip。四震荡指标、每100控制步指标、推理耗时和配对区间见artifacts/direct_eval_statistics.json、direct_evaluation/episodes.csv。动作总变化量单位为m，T角速度由同次角度差分估计，累计量受回合长度影响。',
        '', '模型原件：vendor/official_ppo.pt、vendor/nonofficial_act/model.safetensors；SHA及所有坐标、相机、动作节奏规则见artifacts/direct_eval_protocol.json。']
    (ROOT/'DIRECT_EVAL_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    deliver=['DIRECT_EVAL_REPORT.md','artifacts/direct_eval_statistics.json','artifacts/direct_eval_protocol.json','artifacts/direct_eval_source_manifest.json',
        'direct_evaluation/episodes.csv','direct_evaluation/videos.zip','direct_evaluation/videos/manifest.json']
    save('artifacts/direct_eval_deliverable_manifest.json',dict(files={p:sha(ROOT/p) for p in deliver},raw_episodes=entries_by_label))
    summary=dict(status='complete',evaluation_only=True,optimizer_updates=0,episodes=200,models=models,official_minus_nonofficial=paired['success'],
        native_source_comparability=False,parameter_integrity_verified=True,report='DIRECT_EVAL_REPORT.md',completed_beijing=now())
    save('artifacts/direct_eval_summary.json',summary)
    state('direct_evaluation_complete','direct_evaluation_complete',summary='artifacts/direct_eval_summary.json',evaluation_only=True)
    print(summary,flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        state('needs_attention','direct_evaluation',error=repr(error),traceback=traceback.format_exc());raise
