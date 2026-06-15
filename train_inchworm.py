import os
import csv
import time
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal
from inchworm_env import InchwormEnv

STEPS_PER_ROLLOUT = 4096
EPOCHS = 10
MINIBATCH = 256
CLIP = 0.2
GAMMA = 0.99
LAMBDA = 0.95
LR = 3e-4
ENT_COEF = 0.004          # lower entropy -> crisper, less jittery final gait
VF_COEF = 0.5
MAX_GRAD_NORM = 0.5
TOTAL_UPDATES = 300
LOG_PATH = "logs/train_log.csv"


class ActorCritic(nn.Module):
    def __init__(self, obs_dim=13, act_dim=4, hidden=128):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, act_dim),
        )
        self.log_std = nn.Parameter(torch.zeros(act_dim) - 0.5)
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def dist(self, obs):
        mean = self.actor(obs)
        std = self.log_std.exp().expand_as(mean)
        return Normal(mean, std)

    def value(self, obs):
        return self.critic(obs).squeeze(-1)


def compute_gae(rewards, values, dones, last_value, gamma, lam):
    """Generalized Advantage Estimation. values has len T, last_value bootstraps T."""
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(T)):
        next_value = last_value if t == T - 1 else values[t + 1]
        next_nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * next_nonterminal - values[t]
        last_gae = delta + gamma * lam * next_nonterminal * last_gae
        adv[t] = last_gae
    returns = adv + values
    return adv, returns


def main():
    seed = 6
    torch.manual_seed(seed)
    np.random.seed(seed)

    env = InchwormEnv()
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    ac = ActorCritic(obs_dim=obs_dim, act_dim=act_dim)
    opt = torch.optim.Adam(ac.parameters(), lr=LR)

    obs, _ = env.reset(seed=seed)
    ep_ret, ep_len, ep_x = 0.0, 0, 0.0
    ep_returns, ep_xs = [], []

    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    log_file = open(LOG_PATH, "w", newline="")
    logger = csv.writer(log_file)
    logger.writerow(["update", "mean_return", "mean_x", "mean_step_reward",
                     "loco_reward", "anchor_stance_frac", "action_std"])

    print(f"Training PPO | obs_dim={obs_dim} act_dim={act_dim} | "
          f"{STEPS_PER_ROLLOUT} steps x {TOTAL_UPDATES} updates")
    t_start = time.time()

    for update in range(TOTAL_UPDATES):
        obs_buf = np.zeros((STEPS_PER_ROLLOUT, obs_dim), dtype=np.float32)
        act_buf = np.zeros((STEPS_PER_ROLLOUT, act_dim), dtype=np.float32)
        logp_buf = np.zeros(STEPS_PER_ROLLOUT, dtype=np.float32)
        rew_buf = np.zeros(STEPS_PER_ROLLOUT, dtype=np.float32)
        val_buf = np.zeros(STEPS_PER_ROLLOUT, dtype=np.float32)
        done_buf = np.zeros(STEPS_PER_ROLLOUT, dtype=np.float32)
        anchor_stance = 0
        loco_sum = 0.0

        for t in range(STEPS_PER_ROLLOUT):
            obs_t = torch.as_tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                dist = ac.dist(obs_t)
                val = ac.value(obs_t)
                act = dist.sample()
                logp = dist.log_prob(act).sum(-1)

            next_obs, reward, term, trunc, info = env.step(act.numpy())

            obs_buf[t] = obs
            act_buf[t] = act.numpy()
            logp_buf[t] = logp.item()
            rew_buf[t] = reward
            val_buf[t] = val.item()
            done_buf[t] = 1.0 if term else 0.0  # truncation is not a true terminal

            if (info["tail_anchored"] and info["head_vx"] > 0.1) or \
               (info["head_anchored"] and info["tail_vx"] > 0.1):
                anchor_stance += 1
            loco_sum += info["r_locomotion"]

            ep_ret += reward
            ep_len += 1
            ep_x = info["x"]
            obs = next_obs

            if term or trunc:
                ep_returns.append(ep_ret)
                ep_xs.append(ep_x)
                ep_ret, ep_len, ep_x = 0.0, 0, 0.0
                obs, _ = env.reset()

        with torch.no_grad():
            last_value = ac.value(torch.as_tensor(obs, dtype=torch.float32)).item()
        adv, ret = compute_gae(rew_buf, val_buf, done_buf, last_value, GAMMA, LAMBDA)

        obs_t = torch.as_tensor(obs_buf)
        act_t = torch.as_tensor(act_buf)
        logp_old = torch.as_tensor(logp_buf)
        adv_t = torch.as_tensor(adv)
        ret_t = torch.as_tensor(ret)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        idx = np.arange(STEPS_PER_ROLLOUT)
        for _ in range(EPOCHS):
            np.random.shuffle(idx)
            for start in range(0, STEPS_PER_ROLLOUT, MINIBATCH):
                mb = idx[start:start + MINIBATCH]
                dist = ac.dist(obs_t[mb])
                logp = dist.log_prob(act_t[mb]).sum(-1)
                entropy = dist.entropy().sum(-1).mean()
                ratio = (logp - logp_old[mb]).exp()
                surr1 = ratio * adv_t[mb]
                surr2 = torch.clamp(ratio, 1.0 - CLIP, 1.0 + CLIP) * adv_t[mb]
                pi_loss = -torch.min(surr1, surr2).mean()
                v_loss = (ac.value(obs_t[mb]) - ret_t[mb]).pow(2).mean()
                loss = pi_loss + VF_COEF * v_loss - ENT_COEF * entropy

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), MAX_GRAD_NORM)
                opt.step()

        recent_ret = np.mean(ep_returns[-20:]) if ep_returns else 0.0
        recent_x = np.mean(ep_xs[-20:]) if ep_xs else 0.0
        mean_step_reward = float(rew_buf.mean())
        loco_reward = loco_sum / STEPS_PER_ROLLOUT
        anchor_frac = anchor_stance / STEPS_PER_ROLLOUT
        action_std = ac.log_std.exp().mean().item()
        elapsed = time.time() - t_start
        logger.writerow([update + 1, f"{recent_ret:.3f}", f"{recent_x:.4f}",
                         f"{mean_step_reward:.4f}", f"{loco_reward:.4f}",
                         f"{anchor_frac:.4f}", f"{action_std:.4f}"])
        log_file.flush()
        print(f"Update {update+1:3d}/{TOTAL_UPDATES} | "
              f"MeanRet {recent_ret:8.1f} | MeanX {recent_x:+6.2f}m | "
              f"anchor {anchor_frac:.2f} | std {action_std:.2f} | {elapsed:5.0f}s")

    log_file.close()
    torch.save(ac.state_dict(), "inchworm_policy.pt")
    print("Training complete -> inchworm_policy.pt")


if __name__ == "__main__":
    main()
