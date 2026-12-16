"""Derived deployment export only. Does not alter training or evaluation artifacts."""
from pathlib import Path
import os,sys,json
os.environ.setdefault('CUDA_VISIBLE_DEVICES','')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from safetensors.torch import save_file,load_file
from common import read,save,sha,beijing
from actor import Actor


def main():
    torch.set_num_threads(4)
    catalog=read(ROOT/'artifacts/frozen_models.json');meta=read(ROOT/'data/obstacle_train/manifest.json')['accepted'][0]
    raw=ROOT/'data/obstacle_train'/f"seed_{meta['seed']}.npz"
    with np.load(raw) as z:
        state=z['states'][0].copy();images=z['images'][0].copy()
    obs=dict(state=torch.from_numpy(state[None]),images=torch.from_numpy(images.transpose(0,3,1,2).copy()[None]))
    np.savez_compressed(ROOT/'exports/input_example.npz',state=state,images=images)
    exports={}
    for label,item in catalog['models'].items():
        checkpoint=ROOT/item['checkpoint'];assert sha(checkpoint)==item['checkpoint_sha256']
        payload=torch.load(checkpoint,map_location='cpu',weights_only=False);tensors={k:v.detach().cpu().contiguous().clone() for k,v in payload['actor'].items()}
        folder=ROOT/'exports'/label;folder.mkdir(parents=True,exist_ok=True);p=folder/'model.safetensors'
        save_file(tensors,str(p),metadata={'format':'xarm7_actor','source_checkpoint_sha256':item['checkpoint_sha256'],'source_repository':'shashuo0104/act-pusht','selected_step':str(item['selected_step'])})
        a=Actor().cpu().eval();a.load_state_dict(payload['actor'],strict=True)
        restored=Actor().cpu().eval();loaded=load_file(str(p),device='cpu');restored.load_state_dict(loaded,strict=True)
        assert set(loaded)==set(tensors)
        assert all(torch.equal(loaded[k],tensors[k]) for k in tensors)
        with torch.inference_mode():
            before=a.predict(obs);after=restored.predict(obs);error=float((before-after).abs().max())
        assert error<=1e-6 and torch.isfinite(after).all()
        cfg=dict(format='This project Actor state_dict in safetensors; not an unchanged2D LeRobot policy',
            actor_module='actor.Actor',state_dimension=17,state_order=['q1','q2','q3','q4','q5','q6','q7','dq1','dq2','dq3','dq4','dq5','dq6','dq7','goal_x','goal_y','goal_z'],
            image_order=['front','side'],image_shape_per_view=[3,128,128],actor_image_input='RGB uint8 0..255; this Actor normalizes internally',
            action_dimension=7,action='absolute7-joint actuator targets in radians',prediction_chunk=50,execute_prefix=5,control_hz=20,
            max_target_delta_per_control_step_rad=.06,checkpoint_sha256=item['checkpoint_sha256'],selected_step=item['selected_step'],normalization='all buffers embedded in safetensors',
            implementation='Use the pinned actor.py and vendor/lerobot/modeling_act.py supplied with this experiment',inference_prior='latent0, model.eval')
        save(folder/'config.json',cfg)
        exports[label]=dict(model=str(p),sha256=sha(p),bytes=p.stat().st_size,source_checkpoint_sha256=item['checkpoint_sha256'],
            actor_content_sha256=item['actor_content_sha256'],selected_step=item['selected_step'],all_tensors_identical=True,roundtrip_output_max_error_rad=error,
            fixture_training_seed=meta['seed'],fixture_raw_sha256=sha(raw))
        del a,restored,payload,tensors,loaded
    record=dict(status='PASS',checked_beijing=beijing(),exports=exports,frozen_model_catalog_sha256=sha(ROOT/'artifacts/frozen_models.json'),
        training_or_final_results_changed=False,source_recipe_sha256=sha(Path(__file__)),CPU_only=True)
    save(ROOT/'artifacts/deployment_export_manifest.json',record);print(json.dumps(record,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
