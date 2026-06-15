"""Plot the loping gait signature of the trained policy.

figures/gait_signature.png shows, over time:
  (top)    belly Z-height oscillating (arch up / flatten),
  (bottom) head & tail forward velocities alternating, with shaded REACH / PULL
           stance bands -- proving one end is anchored while the other transfers.
"""
import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from inchworm_env import InchwormEnv
from train_inchworm import ActorCritic

STEPS = 320


def main():
    os.makedirs("figures", exist_ok=True)
    env = InchwormEnv()
    ac = ActorCritic(obs_dim=env.observation_space.shape[0],
                     act_dim=env.action_space.shape[0])
    ac.load_state_dict(torch.load("inchworm_policy.pt", map_location="cpu"))
    ac.eval()

    obs, _ = env.reset(seed=7)
    t, bz, tv, hv = [], [], [], []
    for step in range(STEPS):
        with torch.no_grad():
            act = ac.actor(torch.as_tensor(obs, dtype=torch.float32)).numpy()
        obs, _, term, trunc, info = env.step(act)
        t.append(step * env.dt)
        bz.append(info["belly_z"]); tv.append(info["tail_vx"]); hv.append(info["head_vx"])
        if term:
            break
    t = np.array(t); bz = np.array(bz); tv = np.array(tv); hv = np.array(hv)
    eps = env.ANCHOR_VEL

    fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    fig.suptitle("Loping Gait Signature — Anchor · Reach · Anchor · Pull",
                 fontsize=14, fontweight="bold")

    ax[0].plot(t, bz, color="#2a7", lw=2)
    ax[0].axhline(env.REST_Z, color="k", ls="--", alpha=0.4, label="flat (rest)")
    ax[0].set_ylabel("belly height (m)")
    ax[0].set_title("Medial arch lifts and flattens each stride")
    ax[0].grid(alpha=0.3); ax[0].legend(loc="upper right")

    ax[1].plot(t, tv, color="#c63", lw=1.8, label="tail velocity")
    ax[1].plot(t, hv, color="#36c", lw=1.8, label="head velocity")
    ax[1].axhline(0, color="k", lw=0.8, alpha=0.5)
    ax[1].axhspan(-eps, eps, color="gray", alpha=0.15, label="anchored band (|v|<0.1)")
    # shade reach (tail planted, head moving) and pull (head planted, tail moving)
    reach = (np.abs(tv) < eps) & (hv > eps)
    pull = (np.abs(hv) < eps) & (tv > eps)
    for mask, col, lab in [(reach, "#36c", "REACH"), (pull, "#c63", "PULL")]:
        first = True
        for i in range(len(t)):
            if mask[i]:
                ax[1].axvspan(t[i] - env.dt / 2, t[i] + env.dt / 2, color=col,
                              alpha=0.12, label=lab if first else None)
                first = False
    ax[1].set_ylabel("forward velocity (m/s)")
    ax[1].set_xlabel("time (s)")
    ax[1].grid(alpha=0.3)
    handles, labels = ax[1].get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax[1].legend(uniq.values(), uniq.keys(), loc="upper right", ncol=2)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig("figures/gait_signature.png", dpi=130)
    print("saved figures/gait_signature.png")


if __name__ == "__main__":
    main()
