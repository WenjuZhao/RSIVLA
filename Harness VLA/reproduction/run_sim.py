"""Serve LIBERO with CPU tensors, offscreen camera rendering and a shared action budget."""

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "RPent"))
from robots.libero import env_server
from rpent.utils.egl import cuda_to_egl_map


_upstream_env_cfg = env_server.build_env_cfg


def build_env_cfg(**kwargs):
    cfg = _upstream_env_cfg(**kwargs)
    if cfg.max_episode_steps < 1:
        raise ValueError("max_episode_steps must be positive")
    # Robosuite counts RLinf's 15 settling actions. RLinf resets its own
    # counter after settling and reports the native LIBERO success separately.
    cfg.init_params.ignore_done = True
    return cfg


class BudgetedLiberoEnvFacade(env_server.LiberoEnvFacade):
    def _remaining_steps(self):
        remaining = self._meta["max_episode_steps"] - int(self._env.elapsed_steps[self._env_idx])
        if remaining <= 0:
            raise RuntimeError("The episode action budget is exhausted.")
        return remaining

    def step(self, action):
        self._remaining_steps()
        return super().step(action)

    def chunk_step(self, actions, *, return_all_frames=False):
        # RLinf executes the whole chunk even when it reaches its time limit.
        # Clip before physics so observations and native success stop there.
        actions = actions[: self._remaining_steps()]
        return super().chunk_step(actions, return_all_frames=return_all_frames)


def configure_renderer(gpu):
    # EGL enumerates physical devices independently of CUDA's logical ordinals.
    # Only the camera worker needs a graphics context. RLinf uses CPU tensors.
    if gpu is not None:
        mapping = cuda_to_egl_map()
        if gpu not in mapping:
            raise RuntimeError(f"No NVIDIA EGL renderer for physical GPU {gpu} (mapping {mapping})")
        egl_device = str(mapping[gpu])
        requested = os.environ.get("MUJOCO_EGL_DEVICE_ID")
        if requested is not None and requested != egl_device:
            raise ValueError(f"GPU {gpu} maps to EGL {egl_device}, but MUJOCO_EGL_DEVICE_ID={requested}")
        os.environ["MUJOCO_EGL_DEVICE_ID"] = egl_device
    elif "MUJOCO_EGL_DEVICE_ID" not in os.environ:
        # robosuite needs an explicit renderer index when CUDA is unavailable.
        os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport", choices=["socket", "http"], default="http")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task", type=int, default=9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-episode-steps", type=int, default=10000)
    parser.add_argument("--parent-watch", action="store_true")
    parser.add_argument("--cuda-device", "--render-gpu", type=int,
                        help="Physical NVIDIA GPU for EGL camera rendering")
    args = parser.parse_args()
    configure_renderer(args.cuda_device)

    from rlinf.envs.libero import venv
    from sim_render_idle import render_worker

    venv._worker = render_worker
    env_server.build_env_cfg = build_env_cfg
    env = env_server.make_env(args.task, args.seed, suite_name=args.suite,
                              max_episode_steps=args.max_episode_steps)
    facade = BudgetedLiberoEnvFacade(env, meta={"suite": args.suite, "task": args.task,
                                                "seed": args.seed, "max_episode_steps": args.max_episode_steps})
    try:
        facade.serve(transport=args.transport, host=args.host, port=args.port, parent_watch=args.parent_watch)
    finally:
        env.env.close()


if __name__ == "__main__":
    main()
