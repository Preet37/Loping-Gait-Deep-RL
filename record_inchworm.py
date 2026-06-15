import subprocess
import sys
import mujoco
import numpy as np
import torch
from inchworm_env import InchwormEnv
from train_inchworm import ActorCritic

WIDTH, HEIGHT, FPS = 1280, 720, 50

def open_ffmpeg(out_path):
    return subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
         "-s", f"{WIDTH}x{HEIGHT}", "-pix_fmt", "rgb24", "-r", str(FPS),
         "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
         "-crf", "20", out_path],
        stdin=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )

def main():
    ckpt_path = "inchworm_policy.pt"
    out_path = "inchworm_final.mp4"
    seconds = 16.0

    env = InchwormEnv()

    # Load the trained brain (obs/act dims taken from the env)
    ac = ActorCritic(obs_dim=env.observation_space.shape[0],
                     act_dim=env.action_space.shape[0])
    ac.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    ac.eval()

    renderer = mujoco.Renderer(env.model, height=HEIGHT, width=WIDTH)
    # cinematic scene flags: shadows + ground reflections
    scn = renderer.scene
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_TEXTURE] = 1

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 1.7
    cam.elevation = -16.0
    cam.azimuth = 110.0
    cam.lookat[:] = [0.4, 0.0, 0.12]

    obs, _ = env.reset(seed=7)
    proc = open_ffmpeg(out_path)
    follow_x = 0.4

    print("Rendering video... please wait.")
    for frame in range(int(seconds * FPS)):
        with torch.no_grad():
            act = ac.actor(torch.as_tensor(obs, dtype=torch.float32)).numpy()

        obs, reward, term, trunc, info = env.step(act)

        # smooth (low-pass) camera follow centered between tail and head
        body_center = 0.5 * (info["x"] + info["head_x"])
        follow_x += 0.12 * (body_center - follow_x)
        cam.lookat[0] = follow_x
        # gentle cinematic orbit
        cam.azimuth = 110.0 + 10.0 * np.sin(2 * np.pi * frame / (FPS * 8.0))

        renderer.update_scene(env.data, camera=cam, scene_option=opt)
        proc.stdin.write(renderer.render().tobytes())

        if term or trunc:
            obs, _ = env.reset(seed=7)
            follow_x = 0.4

    proc.stdin.close()
    proc.wait()
    print(f"Saved video to {out_path}!")

if __name__ == "__main__":
    main()