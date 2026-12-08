"""Evaluate the frozen LIBERO Pi0.5 policy directly on a fresh simulator."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

import imageio.v2 as imageio
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "RPent"))
from robots.libero.env_client import LiberoEnvClient
from rpent.utils.http_rpc import HttpRpcClient
from rpent.utils.vla_client import VLAClient
from run_one import notify_inference_done
from verify_episode import video_info


def write_json(path, value):
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def rollout(env, policy, directory, max_steps):
    # LiberoEnvClient already reset at construction. LiberoToolkit resets again
    # immediately before storing state 0; match that sequence on both arms.
    observation, _ = env.reset()
    language = env.get_task_language()
    if not isinstance(language, str) or not language.strip():
        raise ValueError("Simulator returned no task instruction.")
    rgb = np.ascontiguousarray(observation["main_images"])
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("Expected an unbatched uint8 RGB policy observation.")
    digest = hashlib.sha256(rgb.tobytes()).hexdigest()
    initial_image = directory / "agentview_policy.png" / "00.png"
    initial_image.parent.mkdir()
    imageio.imwrite(initial_image, rgb)
    steps = [{"step_idx": 0, "sim_step": 0, "terminated": False, "truncated": False,
              "extras": {"task_language": language}, "initial_rgb_sha256": digest}]
    write_json(directory / "states.json", {"steps": steps})
    # Stream frames and all issued actions; a long failure need not fit in RAM.
    pending_video = directory / ".episode.tmp.mp4"
    sim_steps = 0
    first_terminal_step = None
    started = time.monotonic()
    with (directory / "actions.jsonl").open("x", buffering=1) as trace, \
            imageio.get_writer(pending_video, fps=20) as video:
        while not (env.terminated or env.truncated):
            if observation.get("task_descriptions") != language:
                raise ValueError("Policy observation and native task language disagree.")
            actions, _ = policy.predict_action_batch(observation, mode="eval")
            if (actions.ndim != 2 or actions.shape[1] != 7 or not len(actions)
                    or not np.isfinite(actions).all()):
                raise ValueError(f"Invalid action chunk with shape {actions.shape}.")
            # The server executes every submitted action. Do not cross the
            # agreed horizon if its final chunk is shorter than policy output.
            actions = actions[:max_steps - sim_steps]
            if not len(actions):
                raise RuntimeError("Simulator exhausted its horizon without a terminal flag.")
            observations, _, term, trunc, _ = env.chunk_step(actions, return_all_frames=True)
            term = np.asarray(term, dtype=bool).reshape(-1)
            trunc = np.asarray(trunc, dtype=bool).reshape(-1)
            if len(observations) != len(actions) or len(term) != len(actions) or len(trunc) != len(actions):
                raise ValueError("Simulator returned incomplete per-action observations or flags.")
            ending = np.flatnonzero(term | trunc)
            if ending.size:
                first_terminal_step = sim_steps + int(ending[0]) + 1
            trace.write(json.dumps({"start_step": sim_steps + 1, "actions": actions.tolist(),
                                    "terminated": term.tolist(), "truncated": trunc.tolist()}) + "\n")
            sim_steps += len(actions)
            step = {"step_idx": len(steps), "sim_step": sim_steps, "terminated": bool(env.terminated),
                    "truncated": bool(env.truncated), "extras": {"task_language": language},
                    "command": {"action": "pi05_action_chunk", "size": len(actions)}}
            steps.append(step)
            if env.terminated or env.truncated:
                elapsed = time.monotonic() - started
                write_json(directory / "states.json", {"steps": steps})
            for frame in observations:
                video.append_data(np.ascontiguousarray(frame["main_images"]))
            observation = observations[-1]
        notify_inference_done()
    pending_video.replace(directory / "episode.mp4")
    return {"initial_rgb_sha256": digest, "sim_steps": sim_steps,
            "first_native_terminal_sim_step": first_terminal_step,
            "policy_chunks": len(steps) - 1, "elapsed_s": elapsed,
            "native": {"file": "states.json", "step_idx": len(steps) - 1,
                       "terminated": bool(env.terminated), "truncated": bool(env.truncated),
                       "task_language": language},
            "verdict": "success" if env.terminated else "failure",
            "video": video_info(directory / "episode.mp4")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--task", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--env-endpoint", required=True)
    parser.add_argument("--vla-endpoint", required=True)
    parser.add_argument("--max-episode-steps", type=int, default=10000)
    args = parser.parse_args()
    if args.max_episode_steps <= 0:
        parser.error("--max-episode-steps must be positive")
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if any((directory / name).exists() for name in ("states.json", "actions.jsonl", "summary.json")):
        parser.error("Use a fresh episode directory for each attempt.")
    case = {"suite": args.suite, "task": args.task, "seed": args.seed}
    summary = {"run_directory": str(directory), "task": {**case, "model": "RLinf-Pi05-LIBERO-130-fullshot-SFT"},
               "method": "direct", "max_episode_steps": args.max_episode_steps}
    try:
        env = LiberoEnvClient(HttpRpcClient(args.env_endpoint),
                              expected_meta={**case, "max_episode_steps": args.max_episode_steps})
        policy = VLAClient(HttpRpcClient(args.vla_endpoint))
        summary.update(rollout(env, policy, directory, args.max_episode_steps))
    except Exception as exc:
        traceback.print_exc()
        summary.update(verdict="inconclusive", reason=f"{type(exc).__name__}: {exc}")
    write_json(directory / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return {"success": 0, "failure": 1, "inconclusive": 2}[summary["verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
