"""Measure the reachable horizontal body_length (head_x - tail_x) so we can pick
sane phase-switch thresholds for the CPG state machine."""
import numpy as np
import mujoco

m = mujoco.MjModel.from_xml_path("inchworm.xml")
d = mujoco.MjData(m)
tail_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "link1_tail")
head_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "link5_head")
belly_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "link3_belly")
deg = np.pi / 180.0

def bl(j1, j2, j3, j4):
    mujoco.mj_resetData(m, d)
    d.qpos[3] = j1 * deg
    d.qpos[4] = j2 * deg
    d.qpos[5] = j3 * deg
    d.qpos[6] = j4 * deg
    mujoco.mj_forward(m, d)
    return (d.xpos[head_id][0] - d.xpos[tail_id][0],
            d.xpos[belly_id][2])

print("flat (0,0,0,0):              bl=%.3f belly_z=%.3f" % bl(0, 0, 0, 0))
print("mild arch (-50,70,70,-50):  bl=%.3f belly_z=%.3f" % bl(-50, 70, 70, -50))
print("deep arch (-100,140,140,-100): bl=%.3f belly_z=%.3f" % bl(-100, 140, 140, -100))
print("max j2/j3 only (0,140,140,0): bl=%.3f belly_z=%.3f" % bl(0, 140, 140, 0))
# scan a symmetric arch
print("\nsymmetric arch scan:")
for a in range(0, 101, 10):
    j1 = -a
    j2 = a * 1.4
    j2 = min(j2, 140)
    blv, bz = bl(j1, j2, j2, j1)
    print(f"  j1={-a:4d} j2={j2:5.0f} -> bl={blv:.3f} belly_z={bz:.3f}")
