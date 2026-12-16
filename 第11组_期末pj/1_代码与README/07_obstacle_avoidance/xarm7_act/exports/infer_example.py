"""Load the exported7-joint Actor on CPU. Does not drive a physical robot."""
from pathlib import Path
import argparse,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from safetensors.torch import load_file
from actor import Actor


def main(label):
    model=Actor().cpu().eval();model.load_state_dict(load_file(str(ROOT/'exports'/label/'model.safetensors')),strict=True)
    with np.load(ROOT/'exports/input_example.npz') as z:
        obs=dict(state=torch.from_numpy(z['state'][None]),images=torch.from_numpy(z['images'].transpose(0,3,1,2).copy()[None]))
    with torch.inference_mode():commands=model.predict(obs)
    assert commands.shape==(1,50,7) and torch.isfinite(commands).all()
    print(dict(shape=list(commands.shape),first_target_rad=commands[0,0].tolist(),actuation='Not executed; apply documented controller and limits in simulation'))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--label',default='finetune',choices=['base','finetune']);main(parser.parse_args().label)
