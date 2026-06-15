"""Hand-scripted open-loop loping test to validate physics before RL.

Drives the joints with a periodic arch/extend pattern and reports net X travel
and peak belly height. If a scripted gait can move forward, the RL problem is
well-posed.
"""
import numpy as np
import mujoco

m = mujoco.MjModel.from_xml_path("inchworm.xml")
d = mujoco.MjData(m)

belly_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "link3_belly")
tail_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "link1_tail")
head_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "link5_head")

# Action sign convention to arch: j1<0, j2>0, j3>0, j4<0.
# ctrl in [-1,1]; we phase arch (contract) and extend.
def control(t, period=1.0):
    phase = (t % period) / period
    # arch amplitude ramps up then releases
    arch = np.sin(2 * np.pi * phase)
    arch = max(arch, 0.0)  # only arch up, relax to flat
    a = np.zeros(4)
    a[0] = -arch   # j1 negative
    a[1] = +arch   # j2 positive
    a[2] = +arch   # j3 positive
    a[3] = -arch   # j4 negative
    return a

frame_skip = 10
dt = m.opt.timestep * frame_skip
mujoco.mj_resetData(m, d)
x0 = d.qpos[0]
peak_belly = -1e9
belly_sum = 0.0
n = 0
for step in range(1500):
    t = step * dt
    d.ctrl[:] = control(t)
    for _ in range(frame_skip):
        mujoco.mj_step(m, d)
    bz = d.xpos[belly_id][2]
    peak_belly = max(peak_belly, bz)
    belly_sum += bz
    n += 1
    if step % 150 == 0:
        print(f"t={t:5.2f} x={d.qpos[0]:+.3f} belly_z={bz:+.3f} "
              f"tail_z={d.xpos[tail_id][2]:+.3f} head_z={d.xpos[head_id][2]:+.3f} "
              f"pitch={d.qpos[2]:+.2f}")

print(f"\nNet X travel: {d.qpos[0]-x0:+.3f} m | peak belly_z={peak_belly:.3f} | avg belly_z={belly_sum/n:.3f}")
