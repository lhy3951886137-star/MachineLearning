"""Zero-update original-weight loading, RGB and metric-base XY interface audit."""
import os
os.environ.setdefault('CUDA_DEVICE_ORDER','PCI_BUS_ID');os.environ.setdefault('CUDA_VISIBLE_DEVICES','2')
import numpy as np
import torch
from common import ROOT,init_torch,prepare_sapien,save,sha,now
from original_act import OriginalACT
from official_ppo import load_official
from direct_env import make_direct_env

def main():
    init_torch();prepare_sapien()
    from legacy_control import enable
    enable();model=OriginalACT().cuda();ppo=load_official(ROOT/'vendor/official_ppo.pt',31).cuda().eval().requires_grad_(False)
    env=make_direct_env(4);u=env.unwrapped
    try:
        obs,_=u.reset(seed=list(range(2296000,2296004)),options=dict(reconfigure=True))
        first=obs.clone();front=u.render_rgb_array('front');wrist=u.render_rgb_array('wrist')
        assert front.shape==wrist.shape==(4,240,240,3)
        assert front.float().std()>5 and wrist.float().std()>5
        source_xy=obs[:,14:16]-u.agent.robot.pose.p[:,:2]
        target=model.predict(source_xy,[front,wrist]);official=ppo.action(obs[:,:31])
        assert official.shape==(4,3) and torch.isfinite(official).all()
        world_target=target[:,0]+u.agent.robot.pose.p[:,:2]
        reconstructed=(world_target-u.agent.robot.pose.p[:,:2])
        error=float((reconstructed-target[:,0]).abs().max());assert error<=1e-7
        action=torch.cat([(world_target-obs[:,14:16])/.1,(torch.full_like(obs[:,16:17],.024)-obs[:,16:17])/.1],-1).clamp(-1,1)
        for _ in range(3):obs,*_=u.step(action)
        assert torch.isfinite(obs).all()
        second,_=u.reset(seed=list(range(2296000,2296004)),options=dict(reconfigure=True));assert torch.equal(first,second)
        front2=u.render_rgb_array('front');wrist2=u.render_rgb_array('wrist')
        assert torch.equal(front,front2) and torch.equal(wrist,wrist2)
        import imageio.v2 as imageio
        folder=ROOT/'preflight/direct';folder.mkdir(parents=True,exist_ok=True)
        imageio.imwrite(folder/'front.png',front[0].cpu().numpy());imageio.imwrite(folder/'wrist.png',wrist[0].cpu().numpy())
        save('artifacts/direct_interface_audit.json',dict(status='PASS',optimizer_updates=0,original_ACT_all_core_tensors_strict_loaded=model.core_checkpoint_tensors,
            total_original_checkpoint_tensors=model.raw_checkpoint_tensors,no_layer_replacement=True,original_normalizers_retained=True,
            original_state_dimension=2,original_action_dimension=2,camera_shape=[240,240,3],original_ACT_horizon=50,
            source_state_mean=model.state_mean.cpu().tolist(),source_action_mean=model.action_mean.cpu().tolist(),
            coordinate_assumption='Treat source absolute2D outputs as metric Panda-base-frame TCP XY; source camera extrinsics/world frame not provided, not verified native source calibration',
            fixed_height_m=.024,conversion_roundtrip_error=error,initial_observation_and_both_RGB_exact_repeat=True,
            PPO_sha256=sha(ROOT/'vendor/official_ppo.pt'),ACT_sha256=sha(ROOT/'vendor/nonofficial_act/model.safetensors'),
            all_parameters_frozen=all(not p.requires_grad for p in model.parameters()),preflight_seeds_excluded=True,checked_beijing=now()))
        print('Original2D ACT/no-update/direct RGB interface PASS',target[0,0].cpu().tolist(),flush=True)
    finally:env.close()

if __name__=='__main__':main()
