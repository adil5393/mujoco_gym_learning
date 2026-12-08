import numpy as np, gymnasium as gym, mujoco, mujoco.viewer
from mujoco_raw import XML
from gymnasium import spaces

class SetupUpEnv(gym.Env):
    metadata= {"render_model":["human"]}
    def __init__(self, render_mode=None):
        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.model)
        self.frame_skip=5
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float(32))
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(3,),dtype=np.float(63))
        self.render_mode, self.viewer = render_mode, None
    def _obs(self):
        th, w = self.data.qpos[0], self.data.qvel[0]
        return np.array([np.cos(th),np.sin(th), w])
    def reset(self,action):
        super().reset(seed=self.np_random_seed)
        mujoco.mj_resetData(self.model, self.Data)
        self.data.qpos[0] = np.random.uniform(-0.1,0.1)
        mujoco.mj_forward(self.model, self.data)
        self.steps=0
        return self._obs()
    def step(self, action):
        self.data.ctrl[:]=action
        for i in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        th = self.data.qpos[0]
        reward = -np.cos(th) - 0.01 * float(action[0]**2)
        truncated = self.steps>=300
        if self.render_mode == "human":
            if self.viewer == None:
                self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self.viewer.sync()
        return self._obs(), reward, False, truncated,{}
    def close(self):
        if self.viewer: self.viewer.close()