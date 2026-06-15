"""Probe the inchworm model to understand qpos layout and joint sign conventions.

We set various joint angles and read the Cartesian Z heights of tail/belly/head
so we know which sign of each hinge produces an upward (inverted-U) arch.
"""
import numpy as np
import mujoco

m = mujoco.MjModel.from_xml_path("inchworm.xml")
d = mujoco.MjData(m)

print("=== MODEL TOPOLOGY ===")
print("nq (qpos):", m.nq, " nv (qvel):", m.nv, " nu (act):", m.nu)
for j in range(m.njnt):
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
    jtype = m.jnt_type[j]
    qadr = m.jnt_qposadr[j]
    rng = m.jnt_range[j]
    print(f"  joint[{j}] name={name} type={jtype} qposadr={qadr} range={rng} limited={m.jnt_limited[j]}")

print("\n=== BODIES ===")
for b in range(m.nbody):
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
    print(f"  body[{b}] {name}")

tail_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "link1_tail")
belly_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "link3_belly")
head_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "link5_head")

def show(label):
    mujoco.mj_forward(m, d)
    print(f"\n{label}")
    print(f"  tail  z={d.xpos[tail_id][2]:+.3f} x={d.xpos[tail_id][0]:+.3f}")
    print(f"  belly z={d.xpos[belly_id][2]:+.3f} x={d.xpos[belly_id][0]:+.3f}")
    print(f"  head  z={d.xpos[head_id][2]:+.3f} x={d.xpos[head_id][0]:+.3f}")

# Identify hinge qpos addresses for j1..j4
jadr = {}
for nm in ["j1", "j2", "j3", "j4"]:
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm)
    jadr[nm] = m.jnt_qposadr[jid]
print("\nhinge qpos addresses:", jadr)

mujoco.mj_resetData(m, d)
show("Rest pose (all zero):")

# Try the existing ranges' "arch" direction: j1=+, j2=-, j3=-, j4=+
deg = np.pi / 180.0
mujoco.mj_resetData(m, d)
d.qpos[jadr["j1"]] = 60 * deg
d.qpos[jadr["j2"]] = -120 * deg
d.qpos[jadr["j3"]] = -120 * deg
d.qpos[jadr["j4"]] = 60 * deg
show("Config A  (j1=+60, j2=-120, j3=-120, j4=+60):")

# Opposite signs
mujoco.mj_resetData(m, d)
d.qpos[jadr["j1"]] = -60 * deg
d.qpos[jadr["j2"]] = 120 * deg
d.qpos[jadr["j3"]] = 120 * deg
d.qpos[jadr["j4"]] = -60 * deg
show("Config B  (j1=-60, j2=+120, j3=+120, j4=-60):")

# Single joint probes to learn sign of each
for nm in ["j1", "j2", "j3", "j4"]:
    for sgn in (+1, -1):
        mujoco.mj_resetData(m, d)
        d.qpos[jadr[nm]] = sgn * 45 * deg
        mujoco.mj_forward(m, d)
        print(f"{nm}={sgn*45:+.0f}deg -> belly_z={d.xpos[belly_id][2]:+.3f} head_z={d.xpos[head_id][2]:+.3f} head_x={d.xpos[head_id][0]:+.3f}")
