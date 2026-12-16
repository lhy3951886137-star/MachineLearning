import inspect
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.envs.tasks.tabletop.push_t import PushTEnv
print(inspect.getsource(BaseEnv.reset))
print(inspect.getsource(PushTEnv._initialize_episode))
