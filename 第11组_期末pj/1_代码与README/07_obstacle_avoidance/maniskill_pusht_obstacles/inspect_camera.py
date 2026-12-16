import os
os.environ.setdefault('VK_ICD_FILENAMES','/etc/vulkan/icd.d/nvidia_icd.json')
import inspect
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import Camera,CameraConfig
print(inspect.getsource(CameraConfig))
for name in ['render_rgb_array','get_human_render_camera_images','_setup_sensors']:
    if hasattr(BaseEnv,name):print(inspect.getsource(getattr(BaseEnv,name)))
print(inspect.getsource(Camera.capture))
print(inspect.signature(Camera.get_obs))
