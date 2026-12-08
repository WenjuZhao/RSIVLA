"""Run a reactive LIBERO episode and reflect with the same local Qwen service."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REACTIVE = Path("/home/wjzh/project/RSIVLA/Harness VLA/context_limit_retry/reproduction")
PYTHON = REACTIVE / ".venv-planner/bin/python"
sys.path.insert(0, str(REACTIVE))
import run_one
from verify_episode import verify

from reflection import generate_reflection


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name, delete=False) as file:
        tmp = Path(file.name)
        try:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
            file.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def save(path, obj):
    atomic_write(path, (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())


def read(path):
    return json.loads(path.read_bytes()) if path.exists() else None


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@contextmanager
def qwen_service(gpu, attempt):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, QWEN_GPU=str(gpu), QWEN_PORT=str(port),
               QWEN_GPU_MEMORY_UTILIZATION="0.76", QWEN_MAX_MODEL_LEN="65536")
    url = f"http://127.0.0.1:{port}/v1"
    with (attempt / "qwen_rsi_server.log").open("a") as log:
        print(f"{stamp()} Starting Qwen on physical GPU {gpu} at {url}", file=log, flush=True)
        process = subprocess.Popen(["bash", str(REACTIVE / "start_qwen.sh")], env=env,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            yield url, process
        finally:
            # vLLM can spawn children in this session. Clean them up even if
            # the API process exited before its engine workers.
            run_one.stop_service(process)
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def run_rollout(args, endpoint, qwen, memory_hash):
    original_wait = run_one.wait_for_qwen
    original_planner = run_one.run_planner
    record_config = run_one.record_configuration
    stop_services = run_one.stop_services

    def wait_for_owned_qwen(url, process, watched):
        return original_wait(url, qwen, [*watched, ("qwen", qwen)])

    def start_memory_planner(command, env, output, services, inference_done):
        if Path(command[2]) != REACTIVE / "run_qwen.py":
            raise RuntimeError(f"Unexpected planner executable: {command[2]}")
        command = list(command)
        command[2] = str(HERE / "planner_memory.py")
        memory_env = dict(env, RSI_MEMORY_SNAPSHOT=str(args.episode_dir.parent / "rsi_memory.txt"),
                          RSI_MEMORY_SHA256=memory_hash)
        # Observe external Qwen failures just like an internal server. Keep it
        # online when the planner releases the simulator, VLA and SAM.
        watched = [*services, ("qwen", qwen)]
        def stop_rollout_services(owned):
            return stop_services([process for process in owned if process is not qwen])
        with patch.object(run_one, "stop_services", stop_rollout_services):
            return original_planner(command, memory_env, output, watched, inference_done)

    def record_rsi_config(output, suite, task, seed, planner, timeout, details, *, env):
        details = dict(details, qwen_server_owner="rsi_episode", qwen_gpu=str(args.gpu),
                       qwen_gpu_memory_utilization=0.76, rsi_scheme=args.scheme,
                       prior_memory_sha256=memory_hash)
        record_config(output, suite, task, seed, planner, timeout, details, env=env)

    argv = [str(REACTIVE / "run_one.py"), "--single-gpu", str(args.gpu), "--planner", "qwen",
            "--qwen-url", endpoint, "--suite", args.suite, "--task", str(args.task_id),
            "--seed", str(args.seed), "--max-episode-steps", "10000", "--planner-timeout-s", "1200",
            "--output-dir", str(args.episode_dir)]
    # Keep service orchestration, scoring, retry handling, and model parameters
    # in the baseline launcher. The shim changes only the initial user prompt.
    with (patch.object(sys, "argv", argv), patch.object(run_one, "run_planner", start_memory_planner),
          patch.object(run_one, "wait_for_qwen", wait_for_owned_qwen),
          patch.object(run_one, "record_configuration", record_rsi_config)):
        return run_one.main()


def run_locked(args):
    episode = args.episode_dir
    attempt = episode.parent
    prior = args.memory_file.read_bytes()
    prior.decode("utf-8")
    identity = {"scheme": args.scheme, "suite": args.suite, "task": args.task_id, "seed": args.seed,
                "episode_dir": str(episode), "memory_sha256": hashlib.sha256(prior).hexdigest()}
    request_path = attempt / "rsi_request.json"
    snapshot = attempt / "rsi_memory.txt"
    if request_path.exists():
        if read(request_path) != identity or snapshot.read_bytes() != prior:
            raise ValueError("This attempt already belongs to another case or prior-memory snapshot.")
    else:
        if episode.exists():
            raise ValueError("Episode directory already exists without an RSI request identity.")
        atomic_write(snapshot, prior)
        save(request_path, identity)

    summary_file = episode / "summary.json"
    reflection_file = episode / "reflection.json"
    timing = attempt / "rollout_timing.json"
    scored = False
    if episode.exists():
        summary = verify(episode, inspect_video=False)
        if summary["verdict"] not in {"success", "failure"}:
            save(summary_file, summary)
            print("Existing rollout is inconclusive; preserve it and use a fresh attempt for a new rollout.", flush=True)
            return 2
        # Retain the launcher's video and timing metadata when the native result agrees.
        if not summary_file.exists() or read(summary_file).get("verdict") != summary["verdict"]:
            save(summary_file, summary)
        scored = True
        previous = read(reflection_file)
        if previous and previous.get("status") == "ok" and previous.get("scope") == args.scheme:
            print("Scored rollout and reflection already exist.", flush=True)
            return 0
        print("Resuming reflection for existing scored rollout.", flush=True)
    t0 = time.monotonic()
    if not scored:
        save(timing, {"started_utc": stamp(), "gpu": args.gpu})
    try:
        with qwen_service(args.gpu, attempt) as (endpoint, process):
            if not scored:
                rc = run_rollout(args, endpoint, process, identity["memory_sha256"])
                elapsed = round(time.monotonic() - t0, 3)
                save(timing, {**read(timing), "finished_utc": stamp(), "wall_s": elapsed, "returncode": rc})
                episode.mkdir(exist_ok=True)
                summary = verify(episode)
                save(summary_file, summary)
                print(f"Rollout {summary['verdict']} after {elapsed:.3f}s: {summary['reason']}", flush=True)
                if summary["verdict"] not in {"success", "failure"}:
                    return 2
                scored = True
            run_one.wait_for_qwen(endpoint, process, [("qwen", process)])
            result = generate_reflection(episode, args.scheme, base_url=endpoint)
            save(reflection_file, result)
            print(f"Reflection {result['status']}.", flush=True)
            return 0 if result["status"] == "ok" else 3
    except (OSError, ValueError, RuntimeError, TimeoutError, subprocess.SubprocessError) as error:
        detail = f"{type(error).__name__}: {error}"
        if scored:
            save(reflection_file, {"status": "error", "scope": args.scheme, "error": detail,
                                   "reflection": None, "inference_calls": 0})
            print(f"Reflection error: {detail}", file=sys.stderr, flush=True)
            return 3
        episode.mkdir(exist_ok=True)
        save(episode / "infrastructure_error.json", {"phase": "rollout", "error": detail})
        summary = verify(episode, inspect_video=False)
        save(summary_file, summary)
        save(timing, {**read(timing), "finished_utc": stamp(), "wall_s": round(time.monotonic() - t0, 3),
                      "error": detail})
        print(f"Rollout infrastructure error: {detail}", file=sys.stderr, flush=True)
        # A simulator terminal may have committed just before a service failed.
        return 3 if summary["verdict"] in {"success", "failure"} else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheme", choices=("task", "action"), required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--suite", choices=("libero_object_lan", "libero_object_object"), required=True)
    parser.add_argument("--task-id", type=int, choices=range(10), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--episode-dir", type=Path, required=True)
    parser.add_argument("--memory-file", type=Path, required=True)
    args = parser.parse_args()
    if args.gpu < 0 or args.seed < 0:
        parser.error("GPU and seed must be nonnegative.")
    args.episode_dir = args.episode_dir.resolve()
    args.memory_file = args.memory_file.resolve(strict=True)
    args.episode_dir.parent.mkdir(parents=True, exist_ok=True)
    with (args.episode_dir.parent / "rsi_episode.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "Another worker is using this attempt.\n")
        return run_locked(args)


if __name__ == "__main__":
    if Path(sys.prefix).resolve() != (REACTIVE / ".venv-planner").resolve():
        os.execv(str(PYTHON), [str(PYTHON), "-u", "-B", str(Path(__file__).resolve()), *sys.argv[1:]])
    def interrupt(signum, frame):
        raise SystemExit(128 + signum)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)
    raise SystemExit(main())
