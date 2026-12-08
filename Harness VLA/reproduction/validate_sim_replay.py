"""Replay the interrupted Object-Task trajectory and check its native observations."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import signal
import time

import numpy as np
from PIL import Image


from sim_render_idle import IDLE_SECONDS
from validate_sim_idle import MEMORY_TOLERANCE_MIB, digest, gpu_sample, members, observe, owned_simulator, require_idle_gpu

ARCHIVE = Path("/disk1/wjzh/LLMDM/runs/harness-vla/formal_object_40pairs_20261123/"
               "libero_object_task/task-2_seed-3/pi05/attempt-0001/episode")
META = {"suite": "libero_object_task", "task": 2, "seed": 3, "max_episode_steps": 10000}
EXPECTED_STEPS = 7785
MIN_AGE = 13 * 60


def digest_rgb(frame):
    img = np.asarray(frame)
    if img.dtype != np.uint8 or img.shape != (256, 256, 3):
        raise ValueError(f"Unexpected RGB observation {img.dtype} {img.shape}")
    return hashlib.sha256(img.tobytes()).hexdigest()


def load_archive():
    config = json.loads((ARCHIVE / "configuration.json").read_bytes())
    if not all(config[key] == expected for key, expected in META.items()):
        raise ValueError("Archived simulator configuration disagrees with the expected scene")
    initial = json.loads((ARCHIVE / "states.json").read_bytes())["steps"][0]
    with Image.open(ARCHIVE / "agentview_policy.png" / "00.png") as img:
        initial_rgb = digest_rgb(img)
    language = initial["extras"]["task_language"]
    if initial_rgb != initial["initial_rgb_sha256"] or not language:
        raise ValueError("Invalid archived initial observation")
    rows = []
    step = 0
    with (ARCHIVE / "actions.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            actions = np.asarray(row["actions"], dtype=np.float32)
            if (row["start_step"] != step + 1 or actions.ndim != 2 or actions.shape[1] != 7
                    or not 1 <= len(actions) <= 5 or not np.isfinite(actions).all()):
                raise ValueError(f"Invalid archived actions following step {step}")
            flags = [np.asarray(row[key]) for key in ("terminated", "truncated")]
            if any(v.dtype != np.bool_ or v.shape != (len(actions),) for v in flags):
                raise ValueError(f"Invalid archived flags following step {step}")
            rows.append((actions, *flags))
            step += len(actions)
    if step != EXPECTED_STEPS:
        raise ValueError(f"Expected {EXPECTED_STEPS} archived actions, found {step}")
    return language, initial_rgb, rows


def replay(env, source, result, ownership_check):
    language, initial_rgb, rows = source
    # LiberoEnvClient resets at construction. The original direct rollout
    # resets once more before capturing its policy observation.
    first, _ = env.reset()
    if env.get_task_language() != language or first["task_descriptions"] != language:
        raise ValueError("Initial task instruction differs from the archived rollout")
    if digest_rgb(first["main_images"]) != initial_rgb:
        raise ValueError("Initial RGB differs from the archived rollout")
    digest_rgb(first["wrist_images"])
    result.update(task_language=language, initial_rgb_sha256=initial_rgb, verified_actions=0)
    next_gpu_check = 0.0
    for chunk, (actions, expected_term, expected_trunc) in enumerate(rows, start=1):
        if time.monotonic() >= next_gpu_check:
            ownership_check()
            next_gpu_check = time.monotonic() + 5
        observations, _, term, trunc, _ = env.chunk_step(actions, return_all_frames=True)
        if (not np.array_equal(term, expected_term) or not np.array_equal(trunc, expected_trunc)
                or len(observations) != len(actions)):
            raise ValueError(f"Replay mismatch after action {result['verified_actions']} in chunk {chunk}")
        for obs in observations:
            if (obs["task_descriptions"] != language or not np.isfinite(obs["states"]).all()
                    or any(obs[k].shape != (256, 256, 3) or obs[k].dtype != np.uint8
                           for k in ("main_images", "wrist_images"))):
                raise ValueError(f"Incomplete camera or state observations in chunk {chunk}")
        result["verified_actions"] += len(actions)
        if chunk % 100 == 0:
            print(f"Verified {result['verified_actions']}/{EXPECTED_STEPS} actions", flush=True)
    result["chunks"] = len(rows)


def validate(gpu, directory, result):
    source = load_archive()
    baseline = result["baseline"] = gpu_sample(gpu)
    require_idle_gpu(baseline)
    with owned_simulator(gpu, directory, META) as (env, process):
        # Starting the clock after the first reset puts the final read safely
        # past 13 minutes even if environment initialization takes a long time.
        ready = time.monotonic()

        def check_gpu():
            owned = members(process)
            sample = gpu_sample(gpu)
            if set(sample["gpu_pids"]) - owned:
                raise RuntimeError("Another job acquired the selected GPU")
            return sample

        replay(env, source, result, check_gpu)
        result["elapsed_after_replay_s"] = round(time.monotonic() - ready, 2)
        check_gpu()
        before = observe(env)
        finished_render = time.monotonic()
        deadline = max(ready + MIN_AGE, finished_render + IDLE_SECONDS + 3)
        # Physics stays in memory. Leave graphics released for the rest of
        # the interval, checking only host process and GPU ownership.
        while time.monotonic() < deadline:
            time.sleep(min(10, max(0.0, deadline - time.monotonic())))
            check_gpu()
        idle = result["idle_before_final_read"] = check_gpu()
        if idle["gpu_pids"] or idle["memory_mib"] > baseline["memory_mib"] + MEMORY_TOLERANCE_MIB:
            raise RuntimeError("GPU resources were retained during the wait")
        result["idle_wait_s"] = round(time.monotonic() - finished_render, 2)
        after = observe(env)
        result["final_read_age_s"] = round(time.monotonic() - ready, 2)
        result["final_hashes"] = {k: digest(v) for k, v in after.items()}
        if any(v.dtype != after[k].dtype or not np.array_equal(v, after[k]) for k, v in before.items()):
            raise ValueError("The final camera images, depth, or robot state changed across the idle interval")
        if env.get_task_language() != source[0] or env.terminated or env.truncated:
            raise ValueError("Final native state differs from the archived unfinished rollout")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.gpu < 0:
        parser.error("--gpu must be nonnegative")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target = args.output_dir / "result.json"
    if target.exists() or (args.output_dir / "env_server.log").exists():
        parser.error("This validation already has output. Use a fresh directory.")
    result = {"passed": False, "gpu": args.gpu, "scene": META, "archive": str(ARCHIVE),
              "started_utc": datetime.now(timezone.utc).isoformat()}
    try:
        validate(args.gpu, args.output_dir, result)
        result["passed"] = True
    except (Exception, KeyboardInterrupt) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["finished_utc"] = datetime.now(timezone.utc).isoformat()
    temporary = args.output_dir / ".result.tmp"
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(target)
    print(f"{target}: {result.get('error', 'passed')}", flush=True)
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupted)
    raise SystemExit(main())

