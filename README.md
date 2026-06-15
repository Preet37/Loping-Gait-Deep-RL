# Loping Gait Deep RL

**Kinematic and energetic trade-offs of gastropod loping gaits — a minimalist articulated rigid-body simulation trained with PPO.**

MuJoCo physics + PyTorch PPO for a 5-link planar crawler that learns a **biological loping (inchworm) gait**: anchor one end, arch the belly, reach or pull the other end forward. The project tests the hypothesis that on **high-friction substrates**, discrete loping is more energy-efficient than continuous adhesive dragging because the robot bypasses kinetic friction during medial liftoff.

**Author:** Preet Karia — Baskin School of Engineering, UC Santa Cruz

---

## Why this matters

Terrestrial gastropods (snails, slugs) normally crawl using pedal waves and a viscoelastic mucus layer. Mucus synthesis can consume **70–80%** of their metabolic budget. On rough or highly porous terrain where mucus is wasted or friction is extreme, species such as *Cornu aspersum* switch to a **loping gait**: they lift the mid-body off the substrate, leave a discontinuous trail, and move in discrete anchor–reach–anchor–pull cycles.

Most biomimetic snail robotics simulates mucus with expensive fluid–structure interaction (Navier–Stokes). This project takes a different path:

1. **Abstract the snail** as a low-DoF articulated rigid chain with Coulomb friction (no mucus).
2. **Learn the loping gait** with deep reinforcement learning instead of hand-tuned open-loop scripts.
3. **Quantify the crossover** where loping beats dragging using Cost of Transport (CoT) vs substrate friction μ.

That gives a scalable, mucus-free framework for understanding when macroscopic gait switching is energetically optimal — relevant to search-and-rescue crawlers on dry, unstructured terrain.

---

## What we built

### Physics model (`inchworm.xml`)

| Component | Design |
|-----------|--------|
| **Topology** | 5-link planar chain, 4 hinge joints, floating base (slide X, slide Z, pitch) |
| **Anchors** | Head & tail: high friction (μ ≈ 3), extra mass → grip the ground |
| **Belly** | Medial links: low friction → slip while lifted during the arch |
| **Kinematics** | Joint ranges enforce an **inverted-U arch only** (no backward "W" fold) |
| **Visuals** | Overlapping capsules, snail head + eye stalks, glossy materials, shadows |

Friction priority is tuned so each link’s contact friction wins over the floor — enabling real anchor/slip differential (verified in `probe_friction.py`).

### RL environment (`inchworm_env.py`)

The reward encodes **conditional anchoring** — the defining feature of loping:

- Reward **head forward velocity** only when **tail is anchored** (|v_tail| < 0.1 m/s) → *Reach*
- Reward **tail forward velocity** only when **head is anchored** → *Pull*
- Reward **belly height** → force medial arch / liftoff (reduces contact area)
- Penalize backsliding, jerky actions, and tumbling (pitch > 45°)

Moving both ends at once earns nothing, so the policy cannot settle on continuous dragging.

### Training (`train_inchworm.py`)

- **Algorithm:** PPO with GAE(λ), clipped surrogate, value loss, entropy bonus
- **Network:** 128-hidden Tanh actor–critic, 17-dim observations (joint state + belly height, body length, end velocities)
- **Logging:** `logs/train_log.csv` — episode return, locomotion reward, anchored-stance fraction, action std

### Evaluation & experiments

| Script | Purpose |
|--------|---------|
| `evaluate_gait.py` | Deterministic rollout: X-distance, belly oscillation, anchoring purity |
| `plot_training.py` | Learning curves: reward climb, anchor emergence |
| `plot_gait.py` | Belly height + head/tail velocity alternation (REACH / PULL bands) |
| `experiment_cot.py` | **CoT vs μ** — drag (CoT = μ) vs learned lope (CoT ≈ flat ~1.2) |
| `record_inchworm.py` | Render `inchworm_final.mp4` via ffmpeg |

---

## Key results

### Learned gait (deterministic policy, 1000 steps)

- **+18–20 m** forward travel
- **~36 loping cycles** with belly Z swinging **0.05 → 0.39 m**
- **~69%** of steps in single-anchor stance (one end planted, other moving)
- Head-reach / tail-pull anchoring purity **~0.5 / 0.6**

### Training emergence

- Locomotion reward: **−0.22 → +20.6** (negative → positive as anchoring is learned)
- Anchored-stance fraction: **21% → 68%**

### Energetic crossover (core thesis)

| Gait | CoT vs friction μ |
|------|-------------------|
| **Continuous drag** | CoT = μ (linear — full ventral contact, always fighting friction) |
| **Learned loping** | CoT ≈ 1.2–1.3 (flat — medial segments lift, anchors don’t slide) |

**Crossover at μ* ≈ 1.35:** below this, dragging is cheaper (smooth terrain); above it, loping wins (rough terrain). Matches the biological intuition: snails lope on high-friction surfaces to avoid burning energy on continuous shear.

![Cost of Transport crossover](figures/cot_vs_friction.png)

![Training curves](figures/training_reward.png)

![Gait signature](figures/gait_signature.png)

---

## Quick start

### Requirements

- Python 3.10+
- [MuJoCo](https://mujoco.org/) 3.x
- [ffmpeg](https://ffmpeg.org/) (for video rendering)

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Train

```bash
python train_inchworm.py
# → inchworm_policy.pt, logs/train_log.csv
```

### Evaluate

```bash
python evaluate_gait.py
```

### Generate figures

```bash
python plot_training.py      # figures/training_reward.png
python plot_gait.py          # figures/gait_signature.png
python experiment_cot.py     # figures/cot_vs_friction.png, velocity_profile.png, efficiency_bar.png
```

### Record video

```bash
python record_inchworm.py    # → inchworm_final.mp4
```

---

## Repository layout

```
inchworm.xml           # MuJoCo model (5-link snail crawler)
inchworm_env.py        # Gymnasium env + conditional-anchor reward
train_inchworm.py      # PPO training loop
evaluate_gait.py       # Policy evaluation metrics
record_inchworm.py     # MP4 rendering
plot_training.py       # Training / anchoring learning curves
plot_gait.py           # Gait signature plots
experiment_cot.py      # Drag vs lope Cost-of-Transport sweep
probe_*.py             # Kinematics / friction diagnostics
inchworm_policy.pt     # Trained weights
inchworm_final.mp4     # Demo render
figures/               # Result plots
logs/train_log.csv     # Per-update training metrics
requirements.txt
```

---

## Research context

This simulation implements the rigid-body abstraction and CoT framework described in:

> **Kinematic and Energetic Trade-offs of Gastropod Loping Gaits: A Minimalist Articulated Rigid-Body Simulation**  
> Preet Karia, UC Santa Cruz

Biological reference: McKee, Voltzow & Pernet (2013) — substrate attributes determine gait in terrestrial gastropods; loping reduces contact area and mucus expenditure on high-friction substrates.

---

## License

MIT — see repository for details.
