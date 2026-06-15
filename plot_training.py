"""Plot the PPO learning curves from logs/train_log.csv.

Produces figures/training_reward.png with four panels showing:
  (1) mean episode return climbing,
  (2) mean per-step reward crossing from negative -> positive,
  (3) the anchored-stance fraction emerging (the Anchor-Reach-Anchor-Pull gait),
  (4) the exploration std annealing as the gait is locked in.
"""
import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOG_PATH = "logs/train_log.csv"
OUT = "figures/training_reward.png"


def load(path):
    rows = {k: [] for k in ["update", "mean_return", "mean_x",
                            "mean_step_reward", "loco_reward",
                            "anchor_stance_frac", "action_std"]}
    with open(path) as f:
        for r in csv.DictReader(f):
            for k in rows:
                rows[k].append(float(r[k]))
    return {k: np.array(v) for k, v in rows.items()}


def main():
    os.makedirs("figures", exist_ok=True)
    d = load(LOG_PATH)
    u = d["update"]

    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle("Inchworm/Snail PPO Training — Emergence of the Loping Gait",
                 fontsize=15, fontweight="bold")

    ax[0, 0].plot(u, d["mean_return"], color="#2a7", lw=2)
    ax[0, 0].set_title("Mean Episode Return")
    ax[0, 0].set_xlabel("PPO update"); ax[0, 0].set_ylabel("return")
    ax[0, 0].grid(alpha=0.3)

    lr = d["loco_reward"]
    ax[0, 1].axhline(0, color="k", lw=1, ls="--", alpha=0.6)
    ax[0, 1].plot(u, lr, color="#c63", lw=2)
    ax[0, 1].fill_between(u, lr, 0, where=lr >= 0, color="#2a7", alpha=0.25, label="positive (loping)")
    ax[0, 1].fill_between(u, lr, 0, where=lr < 0, color="#c33", alpha=0.25, label="negative (slipping back)")
    ax[0, 1].set_title("Locomotion Reward — climbs from NEGATIVE to POSITIVE")
    ax[0, 1].set_xlabel("PPO update"); ax[0, 1].set_ylabel("anchored-progress reward / step")
    ax[0, 1].legend(loc="lower right"); ax[0, 1].grid(alpha=0.3)

    ax[1, 0].plot(u, 100 * d["anchor_stance_frac"], color="#36c", lw=2)
    ax[1, 0].set_title("Anchored-Stance Fraction (one end planted, other moving)")
    ax[1, 0].set_xlabel("PPO update"); ax[1, 0].set_ylabel("% of steps")
    ax[1, 0].grid(alpha=0.3)

    ax[1, 1].plot(u, d["action_std"], color="#849", lw=2)
    ax[1, 1].set_title("Policy Exploration Std (annealing)")
    ax[1, 1].set_xlabel("PPO update"); ax[1, 1].set_ylabel("action std")
    ax[1, 1].grid(alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT, dpi=130)
    print(f"saved {OUT}")
    print(f"  return: {d['mean_return'][0]:.0f} -> {d['mean_return'][-1]:.0f}")
    print(f"  locomotion reward: {lr[0]:+.2f} -> {lr[-1]:+.2f}")
    print(f"  anchored stance: {100*d['anchor_stance_frac'][0]:.0f}% -> {100*d['anchor_stance_frac'][-1]:.0f}%")


if __name__ == "__main__":
    main()
