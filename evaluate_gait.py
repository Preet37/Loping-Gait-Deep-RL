"""Evaluate a trained inchworm policy.

Loads inchworm_policy.pt, runs the deterministic (mean) policy for 1000 steps,
and reports X-distance, belly-arch oscillation, the number of loping cycles, and
ANCHORING QUALITY -- i.e. how often one end stays planted while the other
translates (the defining feature of a true loping gait vs. a continuous drag).
"""
import sys
import numpy as np
import torch
from inchworm_env import InchwormEnv
from train_inchworm import ActorCritic

STEPS = 1000
MOVE_VEL = 0.1  # an end is "moving forward" above this m/s


def main(ckpt_path="inchworm_policy.pt"):
    env = InchwormEnv()
    ac = ActorCritic(obs_dim=env.observation_space.shape[0],
                     act_dim=env.action_space.shape[0])
    ac.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    ac.eval()

    obs, _ = env.reset(seed=123)
    x_start = env.data.xpos[env.tail_id][0]

    belly_zs, pitches = [], []
    tvx, hvx = [], []
    terminated_early = False

    for step in range(STEPS):
        with torch.no_grad():
            act = ac.actor(torch.as_tensor(obs, dtype=torch.float32)).numpy()
        obs, reward, term, trunc, info = env.step(act)
        belly_zs.append(info["belly_z"])
        pitches.append(abs(info["tail_pitch"]))
        tvx.append(info["tail_vx"])
        hvx.append(info["head_vx"])
        if term:
            terminated_early = True
            print(f"  [terminated at step {step} - tumbled]")
            break

    belly_zs = np.array(belly_zs)
    tvx = np.array(tvx)
    hvx = np.array(hvx)
    x_final = env.data.xpos[env.tail_id][0]
    dist = x_final - x_start

    # count loping cycles = rising crossings of the belly through its midline
    mid = 0.5 * (belly_zs.min() + belly_zs.max())
    above = belly_zs > mid
    cycles = int(np.sum(above[1:] & ~above[:-1]))

    # anchoring purity: when the head reaches forward, is the tail planted?
    head_reach = hvx > MOVE_VEL
    tail_pull = tvx > MOVE_VEL
    reach_purity = float(np.mean(np.abs(tvx[head_reach]) < env.ANCHOR_VEL)) if head_reach.any() else 0.0
    pull_purity = float(np.mean(np.abs(hvx[tail_pull]) < env.ANCHOR_VEL)) if tail_pull.any() else 0.0
    # fraction of steps in a clean single-anchor stance (exactly one end planted, other moving)
    one_anchored = np.mean(((np.abs(tvx) < env.ANCHOR_VEL) & head_reach) |
                           ((np.abs(hvx) < env.ANCHOR_VEL) & tail_pull))

    print("=" * 60)
    print(f"  Steps run            : {len(belly_zs)}")
    print(f"  Final X-distance     : {dist:+.3f} m")
    print(f"  Loping cycles        : {cycles}")
    print("  --- belly arch oscillation ---")
    print(f"  belly_z mean/std     : {belly_zs.mean():.3f} / {belly_zs.std():.3f}")
    print(f"  belly_z min/max      : {belly_zs.min():.3f} / {belly_zs.max():.3f}  "
          f"(swing {belly_zs.max()-belly_zs.min():.3f} m)")
    print("  --- anchoring quality (true loping signature) ---")
    print(f"  head-reach purity    : {reach_purity:.2f}  (tail planted while head advances)")
    print(f"  tail-pull purity     : {pull_purity:.2f}  (head planted while tail advances)")
    print(f"  single-anchor stance : {one_anchored:.2f}  (fraction of steps)")
    print(f"  Avg |tail pitch|     : {np.mean(pitches):.3f} rad")
    print(f"  Terminated early     : {terminated_early}")
    print("=" * 60)

    belly_swing = belly_zs.max() - belly_zs.min()
    success = (dist >= 2.0 and belly_swing > 0.12 and cycles >= 4
               and max(reach_purity, pull_purity) > 0.5 and not terminated_early)
    print("RESULT:", "SUCCESS - anchored loping (one end planted while the other moves) + arch"
          if success else "NOT YET - keep iterating")
    return dist, belly_swing, cycles, reach_purity, pull_purity


if __name__ == "__main__":
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "inchworm_policy.pt"
    main(ckpt)
