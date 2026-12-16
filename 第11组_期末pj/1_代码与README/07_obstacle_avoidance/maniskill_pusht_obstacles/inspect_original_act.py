import json
from safetensors.torch import load_file
from common import ROOT
weights=load_file(str(ROOT/'vendor/nonofficial_act/model.safetensors'))
for key,value in weights.items():
    if not key.startswith('model.'):
        print(key,list(value.shape),value.flatten().tolist() if value.numel()<50 else 'large')
print('total_tensors',len(weights))
import importlib.util
for name in ['torchvision','lerobot','einops','transformers','huggingface_hub']:
    print(name,importlib.util.find_spec(name))
