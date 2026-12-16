"""Audit the trained frozen policy, paired obstacle results, and delivery artifacts."""
from pathlib import Path
import csv
import datetime
import hashlib
import json
import tarfile

from rnr_core import ROOT,FROZEN,default_config,runtime,make_agent,official_objects,RNRPolicy,sha,dump
import numpy as np
import torch


def fingerprint(agent):
    h=hashlib.sha256()
    for key,tensor in sorted(agent.state_dict().items()):
        h.update(('0/'+key).encode());h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def trained_interface(checkpoint,config):
    runtime(training=True)
    initial=torch.load(ROOT/'checkpoints/initial_random.pt',map_location='cpu',weights_only=False)
    torch.manual_seed(config['seed']);random_agent=make_agent(config)
    assert all(torch.equal(value.cpu(),initial['agent'][key]) for key,value in random_agent.state_dict().items())
    policy=RNRPolicy(checkpoint);scope=official_objects(config)
    assert any(not torch.equal(value.cpu(),initial['agent'][key]) for key,value in policy.agent.state_dict().items())
    reference=json.loads((ROOT/'results/protocol.json').read_text())
    cases=[]
    for seed in reference['seeds'][:10]:
        with np.load(ROOT/f'results/{policy.label}/seed_{seed}.npz') as case:
            # Fixed real observations; repeat the final available sample for short episodes.
            obs=case['state_pre'][:9,:31]
            if not len(obs):obs=case['initial_state'][None,:31]
            cases.append(obs[np.minimum(np.arange(9),len(obs)-1)])
    observations=np.stack(cases,axis=1)
    class RecordedEnvironment:
        def __init__(self):self.index=0;self.actions=[]
        def history(self):return np.stack([observations[max(0,self.index-1)],observations[self.index]],axis=1)
        def reset(self):return self.history(),{}
        def step(self,action):
            self.actions.append(action[:,0].copy());self.index+=1
            info={}
            if self.index==8:
                info={'_final_info':np.ones(10,dtype=bool),'final_info':[
                    {'episode':{'return':0.,'episode_len':8,'success_once':True}} for _ in range(10)]}
            return self.history(),np.zeros(10),np.zeros(10,dtype=bool),np.zeros(10,dtype=bool),info
    env=RecordedEnvironment();before=fingerprint(policy.agent)
    torch.manual_seed(881116)
    scope['evaluate_rnrdp'](10,policy.agent,env,torch.device('cuda'),'laddering',1)
    policy.agent.eval();torch.manual_seed(881116);policy.reset(10,8)
    actual=np.asarray([policy.action(torch.as_tensor(observations[i],device='cuda'),i)[0].cpu().numpy() for i in range(8)])
    error=float(np.abs(np.asarray(env.actions)-actual).max())
    assert error<=1e-4,error
    assert before==fingerprint(policy.agent)
    return {'status':'PASS','initial_weights_match_random_seed_reconstruction':True,
            'trained_weights_differ_from_initial_weights':True,
            'maximum_trained_action_error_vs_unmodified_official_rollout':error,
            'fixed_observation_actions_compared':80,'weights_unchanged_during_interface_audit':True,
            'deployed_fingerprint':before}


def main():
    train=json.loads((ROOT/'training_summary.json').read_text());assert train['status']=='complete'
    summary=json.loads((ROOT/'results/summary.json').read_text());assert summary['status']=='complete'
    protocol=json.loads((ROOT/'training_protocol.json').read_text());config=protocol['config']
    test_protocol=json.loads((ROOT/'results/protocol.json').read_text())
    assert sha(ROOT/'training_protocol.json')==train['training_protocol_sha256']
    assert sha(ROOT/'results/protocol.json')==summary['protocol_sha256']
    for path,expected in {**protocol['source_sha256'],**test_protocol['source_sha256']}.items():assert sha(path)==expected,path
    assert sha(ROOT/config['data_path'])==protocol['dataset']['source_sha256']
    semantics=json.loads((ROOT/'demo_state_roundtrip.json').read_text())
    assert semantics['maximum_observation_semantics_error']<1e-3
    checkpoint=ROOT/'models/rnrdp_best.pt'
    assert sha(checkpoint)==train['best_checkpoint_sha256']==summary['checkpoint_sha256']
    vals=[json.loads(path.read_text()) for path in sorted((ROOT/'validation').glob('step_*.json'))]
    assert all(v['optimizer_updates']==0 and v['episodes']==100 for v in vals)
    selected=max(vals,key=lambda v:(v['success_rate'],v['mean_maximum_coverage'],-v['iteration']))
    assert selected['iteration']==train['selection_iteration']
    assert selected['checkpoint_sha256']==sha(checkpoint)
    assert set(config['validation_seeds']).isdisjoint(test_protocol['seeds'])
    rows=[];videos=[]
    for seed in test_protocol['seeds']:
        folder=ROOT/'results'/summary['policy']
        row=json.loads((folder/f'seed_{seed}.json').read_text())
        assert row['success']+row['collision']+row['timeout']==1
        assert row['optimizer_updates']==0
        old=json.loads((FROZEN/f'results/RAIN_original/seed_{seed}.json').read_text())
        with np.load(folder/f'seed_{seed}.npz',allow_pickle=False) as case:
            n=row['steps']
            assert case['state_pre'].shape==(n,43) and case['action'].shape==(n,6)
            assert case['initial_cubes'].shape==(3,7)
            assert all(np.isfinite(case[key]).all() for key in case.files)
            assert np.array_equal(case['state_pre'][0],case['initial_state'])
            assert np.array_equal(case['state_pre'][1:],case['state_post'][:-1])
            assert np.array_equal(case['state_pre'][:,31:],np.broadcast_to(case['initial_state'][31:],(n,12)))
            assert np.abs(case['action']).max()<=1
            digest=hashlib.sha256(case['initial_physics'].tobytes()+case['initial_state'].tobytes()).hexdigest()
            assert digest==row['initial_state_sha256']==old['initial_state_sha256']
            if row['success']:assert row['final_coverage']>=.90
            if row['timeout']:assert n==200
            assert bool(row['collision'])==(row['peak_obstacle_impulse_Ns']>1e-6)
        rows.append(row)
        path=ROOT/f'results/videos/{summary["policy"]}/seed_{seed}.mp4'
        if path.exists():
            import cv2
            capture=cv2.VideoCapture(str(path));frames=int(capture.get(cv2.CAP_PROP_FRAME_COUNT));fps=capture.get(cv2.CAP_PROP_FPS);capture.release()
            assert frames==row['steps']+1 and abs(fps-20)<.01
            videos.append({'seed':seed,'path':str(path.relative_to(ROOT)),'frames':frames,'fps':fps,'sha256':sha(path)})
    assert len(rows)==100 and len(videos)==3
    assert sum(row['success'] for row in rows)==summary['successes']
    interface=trained_interface(checkpoint,config)
    assert interface['deployed_fingerprint']==summary['fingerprints']['before']==summary['fingerprints']['after']
    dump(ROOT/'trained_interface_audit.json',interface)
    dump(ROOT/'results/videos/manifest.json',videos)
    previous=json.loads((FROZEN/'results/summary.json').read_text())['policies']
    rng=np.random.default_rng(20261116);bootstrap_index=rng.integers(0,100,size=(10000,100))
    paired={}
    for name in previous:
        baseline=[json.loads((FROZEN/f'results/{name}/seed_{seed}.json').read_text()) for seed in test_protocol['seeds']]
        difference=np.asarray([x['success'] for x in rows])-np.asarray([x['success'] for x in baseline])
        paired[name]={'RNR_minus_baseline_success_rate':float(difference.mean()),
                      'paired_layout_bootstrap95':np.quantile(difference[bootstrap_index].mean(1),[.025,.975]).tolist()}
    dump(ROOT/'results/paired_comparisons.json',paired)
    audit={'status':'PASS','training_updates':train['iterations'],'selected_iteration':train['selection_iteration'],
        'final_obstacle_episodes':100,'paired_initial_layouts_match_previous_evaluation':True,
        'weights_unchanged_during_final_evaluation':True,'optimizer_updates_during_final_test':0,
        'training_and_evaluation_sources_unchanged':True,'native_validation_and_obstacle_test_seeds_disjoint':True,
        'demonstration_observation_semantics_error':semantics['maximum_observation_semantics_error'],
        'videos_checked':3,'trained_inference_audit':interface,
        'finished_beijing':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()}
    dump(ROOT/'results/final_audit.json',audit)
    names={'official_PPO_pose_original':'标准官方 PPO（无示范初始化）','ACT_UACT_proposal_C0':'U-ACT 提议网络（ACT 派生，C=0）','RAIN_original':'官方 RAIN'}
    table=['|模型|无碰撞成功率|碰撞率|超时率|来源|','|---|---:|---:|---:|---|']
    for name,result in previous.items():
        table.append(f"|{names[name]}|{result['success_rate']:.0%}|{result['collision_rate']:.0%}|{result['timeout_rate']:.0%}|前轮各100回合，原始权重|")
    table.append(f"|RNR-DP（本地从头训练）|{summary['success_rate']:.0%}|{summary['collision_rate']:.0%}|{summary['timeout_rate']:.0%}|本轮新增100回合|")
    lo,hi=summary['success_wilson95']
    report=f"""# RNR-DP 从头训练与三个随机正方体障碍物推 T 评测

已完成 RNR-DP 从随机初始化训练及最终 100 个三障碍物测试回合。RNR-DP 无碰撞成功 **{summary['successes']}/100（{summary['success_rate']:.0%}）**，Wilson 95% 区间 [{lo:.1%}, {hi:.1%}]；碰撞率 {summary['collision_rate']:.0%}，超时率 {summary['timeout_rate']:.0%}。评测期间优化器更新 0，权重前后指纹一致。

"""+'\n'.join(table)+f"""

每组对应同一批 100 个初始物理场景。前三组引用已完成的评测记录，本轮新增 RNR-DP 100 回合，没有重跑或改写它们的结果。这些现成模型与本地训练模型的训练数据和预算不同，表格不构成严格控制变量的算法排名。

## 训练与 checkpoint

- 固定官方提交：`e1030c9395e77af033161db065e9cb30467aa400`。复用作者未改动的 Agent、UNet、损失、噪声混合采样、EMA 和 Laddering 推理；数据缓存经 1,556 个样本与官方采样逐位比对通过。
- 作者下载脚本指向的原始发布包：714 条 State 轨迹、70,639 个动作步，31 维观测、6 维动作；H5 SHA256：`{protocol['dataset']['source_sha256']}`。未生成额外示范。论文表格写 1000 条/7 维动作，与发布包实物存在差异，按实际发布文件记录。
- 从随机初始化训练，训练种子 20261116；参数约 4.53M。正式更新 **{train['iterations']}** 次，停止原因 `{train['stop_reason']}`。两次预检各 50 次更新使用独立的一次性模型，权重未进入正式训练。
- `obs_horizon=2`、`act_horizon=1`、`pred_horizon=32`、32 个 DDPM 噪声等级、`mix`、`epsilon`、`laddering`；batch 1024、AdamW lr 1e-4、betas (0.95,0.999)、weight decay 1e-6、500 步 warmup + cosine。训练使用 BF16 autocast，参数、EMA、推理保持 FP32。数据动作与末端补齐保留官方实现。
- 预先固定上限 100,000 次更新；每 10,000 次用独立的原生 PushT 100 回合验证；50,000 次之后若连续三次验证无改善则停止。三障碍物最终测试种子未用于选模。
- 部署选中第 **{train['selection_iteration']}** 次更新的 EMA checkpoint，原生验证成功率 **{train['best_native_success_rate']:.0%}**。该验证成绩不是三障碍物测试成绩。
- checkpoint：`models/rnrdp_best.pt`；SHA256：`{sha(checkpoint)}`。保存字段包含 `ema_agent`、`agent`、`config`、`iteration` 和数据哈希；可由 `RNRPolicy` 加载。

## 三障碍物最终测试条件

使用前轮相同的 PandaStick、`pd_ee_delta_pose` 六维控制、31 维原生 State 输入、三个真实碰撞的 4 cm 正方体，reset 随机放置且回合内固定。每回合最多 200 控制步；种子 261116000–261116099。100 个完整初始物理状态及诊断状态与前轮逐个哈希核对一致。

成功要求 T 与目标覆盖率达到 90%，此前机器人任意连杆和 T 均未接触方块。每个物理子步检查接触冲量，阈值 1e-6 Ns；首次成功、首次碰撞或超时结束该回合。

模型没有新增障碍物输入：43 维记录中的最后 12 维只用于诊断，原模型接收前 31 维。因此结果反映原生 PushT 示范训练后的新增障碍物泛化，不能据此宣称它已学会读取方块位置并主动规划绕行。这是单个本地训练种子的基线，非作者发布的预训练 checkpoint，也非完整的论文多种子复现。

## 审计与文件

已核验训练源码和数据哈希、随机初始权重重建、训练与初始权重的变化、独立验证选模、100 个原始轨迹、状态连续性、动作范围、配对场景以及三段固定种子视频。训练后推理与作者原始流程的最大动作误差为 {interface['maximum_trained_action_error_vs_unmodified_official_rollout']:.3g}。

另做了示范观测的运动学还原核查，31 维观测语义与当前环境一致，最大误差 {semantics['maximum_observation_semantics_error']:.3g}。发布文件的部分 `env_states[0]` 与 `obs[0]` 存在旧记录器差异；直接按 `obs[0]` 中的关节及物体状态还原后观测自洽。本轮训练只使用原始 `obs/actions`，未使用或改写这些物理状态记录。

- `results/episodes.csv`：100 回合逐项指标；`results/<policy>/seed_*.npz`：状态、动作、覆盖率、控制器目标、初始物理状态。
- `results/videos/`：与正式评测同次运行记录的前三个固定种子视频。
- `training_protocol.json`、`training_summary.json`、`validation_summary.json`：训练配置、预算、选模及来源。
- `logs/training_metrics.jsonl`：训练损失与进度；`validation/`：每次原生验证的 100 回合记录。
- `results/final_audit.json`、`trained_interface_audit.json`：最终审计；`results/paired_comparisons.json`：相同布局的配对 bootstrap 区间。
- `author_data_receipt.json`、`setup_file_manifest.json`：下载与发布包校验。

原始 DP、A2A、原版 ACT 和“PPO+示范初始化”仍不在本轮新增评测中；它们需要对应已训练模型或另行明确训练范围。

官方来源：[代码](https://github.com/zhuoqun-chen/rnrdp)、[数据下载脚本](https://github.com/zhuoqun-chen/rnrdp/blob/main/scripts/download/download_ms3_data.sh)、[论文](https://arxiv.org/html/2502.12724v2)。

服务器目录 `/home/catlab/rnrdp_from_scratch_20261116`。完成时间（北京时间）：{audit['finished_beijing']}。
"""
    (ROOT/'RNRDP_EVALUATION_REPORT.md').write_text(report,encoding='utf-8')
    dump(ROOT/'results/comparison_summary.json',{'previous':previous,'new_RNRDP':summary})
    with tarfile.open(ROOT/'rnrdp_delivery.tar.gz','w:gz') as archive:
        for name in ['results','models','validation','logs','checkpoints/initial_random.pt','RNRDP_EVALUATION_REPORT.md',
            'training_protocol.json','training_summary.json','validation_summary.json','interface_and_training_audit.json',
            'trained_interface_audit.json','physics_interface_audit.json','pipeline_process.json','pipeline_complete.json',
            'demo_state_roundtrip.json','check_demo_interface.py',
            'author_data_receipt.json','source_downloads.json','setup_file_manifest.json',
            'TRAINING_NOTES.md','plot_results.py',
            'offline_finisher.py','offline_finisher_process.json','background_independence_audit.json',
            'rnr_core.py','train_rnrdp.py','evaluate_rnrdp.py','audit_rnrdp.py','smoke_environment.py','run_pipeline.py','finish_report.py']:
            archive.add(ROOT/name,arcname=name)
    receipt={'path':'rnrdp_delivery.tar.gz','bytes':(ROOT/'rnrdp_delivery.tar.gz').stat().st_size,
             'sha256':sha(ROOT/'rnrdp_delivery.tar.gz'),'audit':audit,'result':{k:summary[k] for k in ['success_rate','collision_rate','timeout_rate']}}
    dump(ROOT/'delivery_receipt.json',receipt);print(json.dumps(receipt),flush=True)


if __name__=='__main__':main()
