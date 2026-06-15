"""Check how MuJoCo combines contact friction between floor and link geoms."""
import mujoco
import numpy as np

xml = """
<mujoco>
  <option gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="10 10 0.1" friction="1.2 0.005 0.0001"/>
    <body name="b_lowfric" pos="0 0 0.05">
      <freejoint/>
      <geom name="g_low" type="box" size="0.05 0.05 0.05" friction="0.1 0.005 0.0001"/>
    </body>
    <body name="b_lowfric_prio" pos="0 1 0.05">
      <freejoint/>
      <geom name="g_low_prio" type="box" size="0.05 0.05 0.05" friction="0.1 0.005 0.0001" priority="1"/>
    </body>
  </worldbody>
</mujoco>
"""
m = mujoco.MjModel.from_xml_string(xml)
d = mujoco.MjData(m)
# step until contact
for _ in range(50):
    mujoco.mj_step(m, d)
print("num contacts:", d.ncon)
for i in range(d.ncon):
    c = d.contact[i]
    g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1)
    g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2)
    print(f"  contact {g1}<->{g2} friction(slide)={c.friction[0]:.3f}")
