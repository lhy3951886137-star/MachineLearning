import os
os.environ.setdefault('VK_ICD_FILENAMES','/etc/vulkan/icd.d/nvidia_icd.json')
import inspect
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.utils.structs.articulation import Articulation
print(inspect.getsource(BaseEnv.get_state_dict))
print(inspect.getsource(Articulation.get_state))
