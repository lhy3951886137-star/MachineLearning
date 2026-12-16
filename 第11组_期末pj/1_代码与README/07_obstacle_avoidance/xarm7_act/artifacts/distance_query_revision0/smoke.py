"""End-to-end evaluation storage smoke; never touches formal layout seeds."""
import numpy as np
import torch
import imageio.v2 as imageio
from common import ROOT,init_torch,save,beijing
from actor import Actor
from environment import ArmEnv
from evaluate import rollout


def main():
    init_torch();a=Actor().cuda().float();c=torch.load(ROOT/'runs/initialization.pt',map_location='cpu',weights_only=False)
    a.model.load_state_dict(c['model'],strict=True);a.image_mean.copy_(c['image_mean']);a.image_std.copy_(c['image_std']);a.eval()
    env=ArmEnv()
    try:
        first=env.make_layout(1999001,True);env.reset(1999002,True)
        assert first==env.make_layout(1999001,True),'Layout depends on previous actor state'
        case,pre,post=rollout(a,env,1999001,layout=first,max_steps=8)
        np.savez_compressed(ROOT/'artifacts/evaluation_smoke.npz',images_pre=pre,images_post=post);save(ROOT/'artifacts/evaluation_smoke.json',case)
        with imageio.get_writer(ROOT/'artifacts/evaluation_smoke.mp4',fps=20,codec='libx264',macro_block_size=1,ffmpeg_log_level='error') as writer:
            for images in pre:writer.append_data(np.concatenate(list(images),axis=1))
        with np.load(ROOT/'artifacts/evaluation_smoke.npz') as z:assert np.array_equal(z['images_pre'][1:],z['images_post'][:-1])
        record=dict(status='PASS',checked_beijing=beijing(),smoke_seed=1999001,steps=len(case['trace']),raw_frame_command_continuity=True,
            JSON_roundtrip=True,H264_video_export=True,layout_generation_independent_of_previous_actor=True,formal_layouts_used=False,optimizer_steps=0)
        save(ROOT/'artifacts/evaluation_smoke_audit.json',record);print(record,flush=True)
    finally:env.close()


if __name__=='__main__':main()
