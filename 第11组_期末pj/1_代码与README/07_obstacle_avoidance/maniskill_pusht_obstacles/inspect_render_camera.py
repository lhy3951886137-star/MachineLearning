import os
os.environ.setdefault('VK_ICD_FILENAMES','/etc/vulkan/icd.d/nvidia_icd.json')
import inspect
from mani_skill.utils.structs.render_camera import RenderCamera
print([n for n in dir(RenderCamera) if 'pose' in n])
for name in ['set_local_pose','set_pose','get_local_pose']:
    if hasattr(RenderCamera,name):print(inspect.getsource(getattr(RenderCamera,name)))
from mani_skill.utils.scene import ManiSkillScene
print(inspect.getsource(ManiSkillScene.get_human_render_camera_images))
