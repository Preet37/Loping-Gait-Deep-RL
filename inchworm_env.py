import numpy as np
import gymnasium as gym
import mujoco


class InchwormEnv(gym.Env):
    """5-link planar inchworm trained to lope via a CONDITIONAL ANCHOR reward.

    Grounded in the loping kinematics of Karia (2026) / McKee et al. (2013):
        Anterior anchor -> medial arch (lift, FN->0) -> posterior anchor -> extend.
    The defining feature is that one end stays PLANTED (zero velocity) while the
    other end translates. We encode this directly:

        * reward forward HEAD motion  ONLY while the TAIL is anchored (|v_tail|<eps)
        * reward forward TAIL motion  ONLY while the HEAD is anchored (|v_head|<eps)
        * reward belly height to force the medial arch / liftoff.

    Moving both ends at once (the old continuous "drag/slither") earns nothing,
    so the optimizer is forced into the discrete Anchor-Reach-Anchor-Pull cycle.
    """

    ANCHOR_VEL = 0.1       # |end velocity| below this m/s counts as "anchored"
    W_REACH = 16.0         # forward head velocity while tail is planted
    W_PULL = 16.0          # forward tail velocity while head is planted
    W_ARCH = 7.0           # belly height above resting -> forces the arch/liftoff
    W_BACKSLIDE = 12.0     # penalty on backward center-of-mass motion
    W_ALIVE = 0.2
    W_CTRL = 0.002
    W_SMOOTH = 0.05        # penalize jerky action changes -> smoother, cleaner motion
    REST_Z = 0.055         # belly height that counts as "flat" (no arch credit)
    TUMBLE_RAD = np.pi / 4

    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path("inchworm.xml")
        self.data = mujoco.MjData(self.model)

        self.tail_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "link1_tail")
        self.belly_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "link3_belly")
        self.head_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "link5_head")

        # obs = qpos[1:] (6) + qvel (7) + [belly_z, body_length, tail_vx, head_vx] (4) = 17
        self.obs_dim = (self.model.nq - 1) + self.model.nv + 4
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(self.model.nu,), dtype=np.float32)

        self.frame_skip = 10
        self.dt = self.model.opt.timestep * self.frame_skip
        self.max_steps = 1000
        self.step_count = 0
        self.tail_vx = 0.0
        self.head_vx = 0.0

    def _body_length(self):
        return self.data.xpos[self.head_id][0] - self.data.xpos[self.tail_id][0]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[3:7] += self.np_random.uniform(-0.05, 0.05, size=4)
        mujoco.mj_forward(self.model, self.data)
        self.step_count = 0
        self.tail_vx = 0.0
        self.head_vx = 0.0
        self.prev_action = np.zeros(self.model.nu, dtype=np.float32)
        return self._get_obs(), {}

    def _get_obs(self):
        extras = np.array([self.data.xpos[self.belly_id][2],
                           self._body_length(),
                           self.tail_vx,
                           self.head_vx], dtype=np.float32)
        return np.concatenate([self.data.qpos[1:], self.data.qvel, extras]).astype(np.float32)

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        self.data.ctrl[:] = action

        tail_x_before = self.data.xpos[self.tail_id][0]
        head_x_before = self.data.xpos[self.head_id][0]

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        tail_x = self.data.xpos[self.tail_id][0]
        head_x = self.data.xpos[self.head_id][0]
        belly_z = self.data.xpos[self.belly_id][2]
        tail_pitch = self.data.qpos[2]

        self.tail_vx = (tail_x - tail_x_before) / self.dt
        self.head_vx = (head_x - head_x_before) / self.dt
        com_vx = 0.5 * (self.tail_vx + self.head_vx)

        tail_anchored = abs(self.tail_vx) < self.ANCHOR_VEL
        head_anchored = abs(self.head_vx) < self.ANCHOR_VEL

        reward = self.W_ALIVE
        reward -= self.W_CTRL * float(np.sum(np.square(action)))
        reward -= self.W_SMOOTH * float(np.sum(np.square(action - self.prev_action)))
        self.prev_action = action.copy()

        # --- CONDITIONAL ANCHOR REWARD ---
        # r_locomotion isolates the actual forward-progress task signal (reach +
        # pull - backslide); it starts negative for a random policy and climbs
        # positive only once a true anchored loping gait is learned.
        r_locomotion = 0.0
        # Reach: head advances ONLY when the tail is planted.
        if tail_anchored:
            r_locomotion += self.W_REACH * max(self.head_vx, 0.0)
        # Pull: tail advances ONLY when the head is planted.
        if head_anchored:
            r_locomotion += self.W_PULL * max(self.tail_vx, 0.0)
        # Discourage net backsliding.
        if com_vx < 0.0:
            r_locomotion += self.W_BACKSLIDE * com_vx
        reward += r_locomotion

        # Arch: force the medial lift (reduces contact area, enables liftoff).
        reward += self.W_ARCH * max(belly_z - self.REST_Z, 0.0)

        self.step_count += 1
        truncated = self.step_count >= self.max_steps
        terminated = bool(abs(tail_pitch) > self.TUMBLE_RAD)
        if terminated:
            reward -= 5.0

        # instantaneous mechanical power of the hinge motors (for Cost of Transport)
        motor_power = float(np.sum(np.abs(self.data.actuator_force * self.data.qvel[3:7])))

        info = {
            "x": tail_x,
            "head_x": head_x,
            "belly_z": belly_z,
            "body_length": head_x - tail_x,
            "tail_vx": self.tail_vx,
            "head_vx": self.head_vx,
            "tail_anchored": tail_anchored,
            "head_anchored": head_anchored,
            "tail_pitch": tail_pitch,
            "forward_velocity": com_vx,
            "motor_power": motor_power,
            "r_locomotion": r_locomotion,
        }
        return self._get_obs(), reward, terminated, truncated, info
