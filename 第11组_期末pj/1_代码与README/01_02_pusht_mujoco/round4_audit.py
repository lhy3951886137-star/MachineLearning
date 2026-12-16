"""Original expert terminal quality and the actual Run1/Run2/Run3 differences."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from round2_common import ROOT,save_json
from round3_audit import coverage
from round3_data import geometry,load_groups,attach_context,statistics

R4=ROOT/'round4'

def summary(rows):
    return dict(episodes=len(rows),mean_coverage=float(np.mean([r['coverage'] for r in rows])),min_coverage=min(r['coverage'] for r in rows),mean_distance_mm=float(np.mean([r['distance_mm'] for r in rows])),mean_angle_deg=float(np.mean([r['angle_deg'] for r in rows])),meeting_new_precision_target=sum(r['coverage']>=.98 and r['distance_mm']<1.5 and r['angle_deg']<1.5 for r in rows))

def run():
    out=R4/'audit';out.mkdir(parents=True,exist_ok=True)
    logs={}
    for line in (ROOT/'data/attempts.jsonl').read_text().splitlines():
        row=json.loads(line)
        if row['success']:logs[row['seed']]=row
    before=[];after=[];reconstruction=0.
    for path in sorted((ROOT/'data').glob('episode_*.npz')):
        with np.load(path) as d:r=d['states'][-1];seed=int(d['seed']);raw=d['states']
        before.append(dict(seed=seed,coverage=float(coverage(r)),distance_mm=float(np.linalg.norm(r[6:8]-r[2:4])*1000),angle_deg=float(abs(np.arctan2(r[4],r[5])-np.arctan2(r[8],r[9]))*180/np.pi)))
        e=logs[seed];after.append(dict(seed=seed,coverage=e['coverage'],distance_mm=e['distance']*1000,angle_deg=float(np.degrees(e['angle']))))
        g=geometry(raw);reconstruction=max(reconstruction,float(abs(raw[:,6:8]-(raw[:,2:4]+g[:,6:8])).max()))
    terminal=dict(saved_last_pre_action=summary(before),recorded_post_last_action=summary(after),post_action_source='collection attempts log, not inferred from pre-action final frame',pre_action_rows=before,post_action_rows=after)
    save_json(out/'original_expert_terminals.json',terminal)
    keys=['steps','batch_size','chunk_size','n_action_steps','use_vae','kl_weight','lr','warmup','dropout','weight_decay','position_noise_m','angle_noise_rad','terminal_sampling_probability','terminal_probability','ema_decay','eval_count','eval_episodes','feature_dim','state_dim']
    paths={'run1':'runs/state_act/config.json','run2_geometry':'round2/runs/state_geometry/config.json','run3_clean_6k':'round3/runs/ablation_clean_no_noise/config.json','run3_history':'round3/runs/act_history_base/config.json'}
    differences={name:{k:v for k,v in json.loads((ROOT/p).read_text()).items() if k in keys} for name,p in paths.items()}
    r1=json.loads((ROOT/'round3/baseline/run1/summary.json').read_text());first20=[r for r in r1['episodes'] if 900000<=r['seed']<900020]
    env_hash=hashlib.sha256((ROOT/'push_t_env.py').read_bytes()).hexdigest();asset_hash=hashlib.sha256((ROOT/'assets/t_block.xml').read_bytes()).hexdigest()
    old=json.loads((ROOT/'environment_manifest.json').read_text())['source_sha256']
    result=dict(configuration_differences=differences,run1_original20_successes=sum(r['success'] for r in first20),run1_original20_n=len(first20),run1_common50_success=r1['success_rate'],original_environment_source_matches=env_hash==old['push_t_env.py'],original_object_asset_matches=asset_hash==old['assets/t_block.xml'],git_repository_present=(ROOT/'.git').exists(),clean_geometry_goal_reconstruction_max_error=reconstruction,old_effective_xy_increment_m=.01,old_raw_osc_output_max_m=.05,new_raw_osc_output_max_m=.02,new_effective_xy_increment_m=.004,implementation='independent PyTorch, not LeRobot; no observation.state/environment_state key dispatch',conclusion='Original frozen checkpoint still reproduces 11/20 on original seeds. Environment and asset hashes match. Training recipe, representation, budget and execution horizon changed; no specific regression cause is established by these differences alone.')
    # Refit the clean ablation statistics from its own training partition.
    groups=load_groups();attach_context(groups,'clean_padded',1,False)
    expected=statistics(groups,'clean_padded',1,False,False);saved=json.loads((ROOT/'round3/runs/ablation_clean_no_noise/stats.json').read_text())
    result['clean_stats_max_error']=max(float(np.max(abs(np.asarray(expected[k])-saved[k]))) for k in expected)
    assert result['clean_stats_max_error']<1e-6 and result['original_environment_source_matches'] and result['original_object_asset_matches']
    save_json(out/'configuration_diff.json',result)
    print(json.dumps(dict(terminal_summary={k:v for k,v in terminal.items() if not k.endswith('rows')},configuration_audit=result)),flush=True)
    return terminal,result

if __name__=='__main__':run()
