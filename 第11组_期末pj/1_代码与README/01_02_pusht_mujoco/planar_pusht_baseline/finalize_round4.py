"""Verify same-run final records, compute frozen statistics, export media/report."""
import csv
import datetime
import math
import numpy as np
from dp_common import ROOT, read, save, sha, oscillation
from final_common import ensure_final
from export_final_videos import export


def wilson(successes,n):
    z=1.959963984540054;p=successes/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [max(0.,center-half),min(1.,center+half)]


def aggregate():
    spec=ensure_final(full=True);catalog=read(ROOT/'artifacts/final_model_catalog.json');models=catalog['models']
    data={};initials={};initial_images={};case_records=[];n=spec['n']
    for label in spec['unique_evaluations']:
        folder=ROOT/'outputs/final'/label;complete=read(folder/'complete.json')
        assert complete['status']=='complete' and complete['n']==50
        assert complete['checkpoint_sha256']==models[label]['checkpoint_sha256']
        values=[]
        for seed in spec['cohort']:
            path=folder/f'seed_{seed}.json';case=read(path);trace=case['trace'];row=case['summary']
            assert case['checkpoint_sha256']==models[label]['checkpoint_sha256']
            assert len(trace)==row['steps'] and 0<len(trace)<=300
            assert trace[0]['pre_state']==case['initial_state']
            assert all(trace[t]['pre_state']==trace[t-1]['post_state'] for t in range(1,len(trace)))
            if seed in initials:assert case['initial_state']==initials[seed]
            else:initials[seed]=case['initial_state']
            with np.load(folder/f'seed_{seed}.npz') as z:
                pre=z['images_pre'];post=z['post_frames96']
                assert pre.shape==post.shape==(len(trace),96,96,3) and pre.dtype==post.dtype==np.uint8
                assert np.array_equal(pre[1:],post[:-1])
                if seed in initial_images:assert np.array_equal(pre[0],initial_images[seed])
                else:initial_images[seed]=pre[0].copy()
            expected=oscillation(case['initial_state'],trace)
            for key in ['pusher_direction_reversals','action_total_variation_px','coverage_cumulative_decline','block_angular_velocity_total_variation_rad_s']:
                assert abs(row[key]-expected[key])<1e-8
            assert abs(row['final_coverage']-trace[-1]['coverage'])<1e-9
            assert abs(row['max_coverage']-max([trace[0]['initial_coverage']]+[r['coverage'] for r in trace]))<1e-9
            assert all(np.isfinite(row[key]) for key in spec['statistics']['metrics'])
            values.append(row);case_records.append(dict(model=label,env_seed=seed,**{k:row[k] for k in spec['statistics']['metrics']}))
        data[label]=values
    for label,item in models.items():
        if 'alias_of' in item:data[label]=data[item['alias_of']]
    rng=np.random.default_rng(spec['statistics']['bootstrap_seed']);idx=rng.integers(0,n,(10000,n))
    results={}
    for label in spec['label_order']:
        item=models[label];rows=data[label];points={};intervals={}
        for metric in spec['statistics']['metrics']:
            array=np.asarray([r[metric] for r in rows],float);points[metric]=float(array.mean())
            intervals[metric]=wilson(int(array.sum()),n) if metric=='success' else np.quantile(array[idx].mean(1),[.025,.975]).tolist()
        owner=item.get('alias_of',label)
        results[label]=dict(title=item['title'],role=item['role'],n=n,checkpoint_sha256=item['checkpoint_sha256'],
            alias_of=item.get('alias_of'),canonical_model=owner,point_estimates=points,ci95=intervals,
            failed_episodes=int(n-sum(r['success'] for r in rows)),raw_result_folder=str(ROOT/'outputs/final'/owner),
            model_checkpoint=item['checkpoint'],observation=item['observation'])
    contrasts=[]
    for a,b in spec['statistics']['paired_contrasts']:
        metrics={}
        for metric in spec['statistics']['metrics']:
            delta=np.asarray([x[metric]-y[metric] for x,y in zip(data[a],data[b])],float)
            metrics[metric]=dict(difference=float(delta.mean()),ci95=np.quantile(delta[idx].mean(1),[.025,.975]).tolist())
        contrasts.append(dict(a=a,b=b,n=n,initial_states_identical=True,
            same_canonical_policy=results[a]['canonical_model']==results[b]['canonical_model'],metrics=metrics))
    stats=dict(cohort='910000-910049 final paired environment test',n_per_policy=n,results=results,paired_contrasts=contrasts,
        canonical_models=spec['unique_evaluations'],label_order=spec['label_order'],unique_execution_episodes=n*len(spec['unique_evaluations']),
        raw_frame_and_trace_alignment_verified=True,all_initial_states_and_initial_RGB_identical=True,
        statistics=spec['statistics'],limitations=spec['limitations'],model_selection_after_test=False)
    save(ROOT/'artifacts/final_statistics.json',stats)
    with (ROOT/'final/comparison.csv').open('w',newline='') as stream:
        fields=['model','role','alias_of','success','success_ci_low','success_ci_high','max_coverage','max_coverage_ci_low','max_coverage_ci_high',
                'final_coverage','pusher_direction_reversals','action_total_variation_px','coverage_cumulative_decline','block_angular_velocity_total_variation_rad_s']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for label in spec['label_order']:
            row=results[label];p=row['point_estimates'];ci=row['ci95']
            writer.writerow(dict(model=label,role=row['role'],alias_of=row['alias_of'],
                **{k:p[k] for k in fields if k in p},success_ci_low=ci['success'][0],success_ci_high=ci['success'][1],
                max_coverage_ci_low=ci['max_coverage'][0],max_coverage_ci_high=ci['max_coverage'][1]))
    with (ROOT/'final/canonical_episodes.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(case_records[0]));writer.writeheader();writer.writerows(case_records)
    return spec,catalog,stats


def report(spec,catalog,stats,media):
    lines=['# PushT CNN Diffusion分阶段实验最终报告','',
        '本轮注册流程完成：标准RGB CNN+U-Net、预测关键点几何先导、连续专家恢复数据及同起点等预算D1C/D2均已执行。',
        '最终模型、归一化、控制器与统计规则在910000–910049解封前冻结；未使用最终结果选模或修改配置。',
        f"共{len(spec['label_order'])}个结果标签、{len(spec['unique_evaluations'])}个不同策略、{stats['unique_execution_episodes']}个实际执行回合；每策略50个共同初始状态。",'',
        '## 最终配对测试','',
        '| 标签 | 角色 | 成功率及Wilson95%区间 | 平均最大覆盖率及bootstrap95%区间 | 平均最终覆盖率 |',
        '|---|---|---|---|---|']
    for label in spec['label_order']:
        row=stats['results'][label];p=row['point_estimates'];ci=row['ci95'];role=row['role']
        if row['alias_of']:role=f"与{row['alias_of']}同一权重/控制器，复用同次结果"
        lines.append(f"| {label} | {role} | {p['success']:.1%} [{ci['success'][0]:.1%}, {ci['success'][1]:.1%}] | {p['max_coverage']:.4f} [{ci['max_coverage'][0]:.4f}, {ci['max_coverage'][1]:.4f}] | {p['final_coverage']:.4f} |")
    lines.extend(['','D1C与D2都按预注册开发选模规则回退到父D1的step0候选，主结果相同并不表示两个新微调权重都改善了泛化。固定10000步末轮以D1C_last/D2_last单独预注册为诊断，保留真实退化结果。',
        '多候选评分在本轮未注册：恢复数据未达到开发收益门槛，且没有已审计的可部署未来轨迹评分器。',
        '','## 四项震荡指标（每回合均值）','',
        '| 模型 | 推动器反转次数 | 动作总变化量px | 覆盖率累计下降量 | 物块角速度变化rad/s |',
        '|---|---:|---:|---:|---:|'])
    for label in spec['label_order']:
        p=stats['results'][label]['point_estimates']
        lines.append(f"| {label} | {p['pusher_direction_reversals']:.3f} | {p['action_total_variation_px']:.2f} | {p['coverage_cumulative_decline']:.4f} | {p['block_angular_velocity_total_variation_rad_s']:.3f} |")
    lines.extend(['','累计指标受回合长度影响；每100控制步指标、推理延迟和全部区间见artifacts/final_statistics.json。延迟为batch5一次模型调用的墙钟时间，评估存在两卡并行负载。',
        '','## 预注册配对差值及95%区间','',
        '| 比较 | 成功率差 | 平均最大覆盖率差 |',
        '|---|---|---|'])
    for row in stats['paired_contrasts']:
        a=row['metrics']['success'];b=row['metrics']['max_coverage']
        lines.append(f"| {row['a']} − {row['b']} | {a['difference']:+.1%} [{a['ci95'][0]:+.1%}, {a['ci95'][1]:+.1%}] | {b['difference']:+.4f} [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] |")
    lines.extend(['','这些是初始状态抽样区间，不能估计训练种子间方差；所有差值为探索性，未作多重比较后的确认性推断。同一策略别名的零区间仅表示身份相同。',
        '','## 阶段结果与解释','',
        'D0为官方外部预训练参考，其训练/归一化与本地留出示范可能重叠；不能称作同数据算法比较。',
        '原RGB/State-ACT为冻结单帧基线，State-ACT使用真值状态；DP使用两帧视觉/推动器。容量、观察历史和训练预算不同。',
        'D3只通过冻结CNN预测关键点作为条件，真值关键点仅作训练标签；D3还屏蔽填充损失，不能将全部差异归于几何表示。',
        '恢复数据来自新训练来源的连续Oracle实际执行轨迹，原门槛全部通过；Oracle结果是教师数据质量，不是纯RGB策略部署性能。921000质量父回合未用于D2训练。',
        '恢复审计器曾误用post[t-1]核对前一帧，修复为pre[t-1]；84条分支的正确前一/当前RGB均MAE=0，数据与门槛未变，原版本和日志保存在artifacts/recovery_revision0。',
        '','## 模型、原始帧与视频','',
        '全部模型路径与SHA：artifacts/final_model_catalog.json；最终冻结协议与源码清单：artifacts/final_protocol.json、final_source_manifest.json。',
        '原始同次执行帧与逐步命令/状态：outputs/final/<canonical_model>/seed_910xxx.npz/.json；选中D1C/D2共享D1的原始执行记录。',
        f"全部失败视频{media['failure_videos']}个，固定初始状态四模型同屏视频{media['paired_videos']}个：final/videos/；索引final/videos/video_index.csv；打包final/final_videos.zip。",
        '视频仅编码保存的同次原始帧，无模型/仿真重跑；同屏对齐结束后的策略保持其真实末帧并标注END。',
        '最终统计：artifacts/final_statistics.json；对比表：final/comparison.csv；实际执行回合表：final/canonical_episodes.csv。',''])
    text='\n'.join(lines);(ROOT/'FINAL_REPORT.md').write_text(text)
    with (ROOT/'REPORT.md').open('a') as stream:stream.write('\n\n'+text)


def main():
    spec,catalog,stats=aggregate();media=export();ensure_final(full=True);report(spec,catalog,stats,media)
    summary=dict(status='complete',completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        registered_training_tasks_complete=5,registered_training_tasks=5,models=stats['results'],paired_contrasts=stats['paired_contrasts'],
        final_cohort=spec['cohort'],unique_policy_evaluations=len(spec['unique_evaluations']),
        unique_execution_episodes=stats['unique_execution_episodes'],alias_labels={'D1C':'D1','D2':'D1'},
        raw_frames_same_execution=True,statistics_path=str(ROOT/'artifacts/final_statistics.json'),
        model_catalog_path=str(ROOT/'artifacts/final_model_catalog.json'),report_path=str(ROOT/'FINAL_REPORT.md'),
        raw_frames_root=str(ROOT/'outputs/final'),video_root=str(ROOT/'final/videos'),video_archive=media['archive'],
        failure_videos=media['failure_videos'],paired_videos=media['paired_videos'],
        candidate_scoring_registered=False,other_algorithm_grid_started=False,single_training_seed_exploratory=True,
        final_protocol_sha256=sha(ROOT/'artifacts/final_protocol.json'),final_source_manifest_sha256=sha(ROOT/'artifacts/final_source_manifest.json'),
        final_model_catalog_sha256=sha(ROOT/'artifacts/final_model_catalog.json'),no_model_selection_after_final=True)
    save(ROOT/'artifacts/final_summary.json',summary);print(dict(status='complete',unique_episodes=stats['unique_execution_episodes'],videos=media['failure_videos']+media['paired_videos']),flush=True)


if __name__=='__main__':main()
