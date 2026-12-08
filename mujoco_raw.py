import time, mujoco, mujoco.viewer

XML="""
<mujoco>
<option timestep="0.01"/>
<worldbody>
<light pos="0 0 3"/>
<geom type="plane" size="2 2 0.1" rgba=".8 .8 .8 1"/>
<body name="pole" pos="0 0 0.6">
<joint name="hinge" type="hinge" axis="0 0.2 0" damping="0.05"/>
<geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.04" mass="1"/>
</body>
</worldbody>
<actuator>
<motor joint="hinge" gear="1" ctrlrange="-1 8"/>
</actuator>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)

data.qpos[0] = 0.0
with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        data.ctrl[0]=0.0
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)
