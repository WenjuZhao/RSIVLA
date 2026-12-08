"""Run one LIBERO-Pro episode using a frozen direct policy or a Harness planner."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener


HERE = Path(__file__).resolve().parent
RUNS = Path("/disk1/wjzh/LLMDM/runs/harness-vla")
QWEN_MODEL = "Qwen3.8-27B"
CODEX_MODEL = "gpt-6-astra"


def notify_inference_done():
    """Tell the launcher that this worker has finished all model and simulator calls."""
    marker = os.environ.get("RPENT_INFERENCE_DONE_FILE")
    if marker:
        try:
            Path(marker).touch()
        except OSError as exc:
            print(f"GPU services will be released on worker exit: {exc}", file=sys.stderr)


def record_configuration(output, suite, task, seed, planner="codex", timeout=1200, qwen=None, *, env=None):
    if env is None:
        env = os.environ
    repo = HERE.parent / "RPent"
    harness = planner != "pi05"
    memory = (repo / "resources/libero").resolve(strict=True) if harness else None
    config = {
        "suite": suite, "task": task, "seed": seed,
        "code_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        "planner": planner, "model": {"qwen": QWEN_MODEL, "codex": CODEX_MODEL,
                                     "pi05": "RLinf-Pi05-LIBERO-130-fullshot-SFT"}[planner],
        "memory_directory": str(memory) if harness else None,
        "pi05_checkpoint": env.get("PI05_CHECKPOINT_PATH") or
                           "/disk1/wjzh/LLMDM/models/RLinf-Pi05-LIBERO-130-fullshot-SFT",
        "sam3_checkpoint": (env.get("SAM3_CHECKPOINT_PATH") or "/disk1/wjzh/LLMDM/models/sam3/sam3.pt") if harness else None,
        "sim_gpu": env.get("SIM_GPU") or "3", "vla_gpu": env.get("VLA_GPU") or "1",
        "sam3_gpu": (env.get("SAM3_GPU") or "3") if harness else None,
        "max_turns": 100 if harness else None, "planner_timeout_s": timeout if harness else None,
        "max_episode_steps": int(env.get("MAX_STEPS", 10000)),
    }
    if planner == "qwen":
        config["enable_thinking"] = False
        config.update(qwen or {})
    elif planner == "codex":
        config["reasoning_effort"] = "low"
    (output / "configuration.json").write_text(json.dumps(config, indent=2) + "\n")


def stop_service(process):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            process.wait()
            return
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def stop_services(owned):
    if owned:
        with ThreadPoolExecutor(max_workers=len(owned)) as pool:
            list(pool.map(stop_service, owned))


def run_planner(command, env, output, services=(), inference_done=None):
    """Report the committed native terminal state while RPent finishes normally."""
    manifest = output / "states.json"
    last_version = None
    started = time.monotonic()
    process = subprocess.Popen(command, env=env, cwd=HERE.parent / "RPent")
    reported = False
    try:
        while True:
            try:
                process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
            for name, service in services:
                if service.poll() is not None:
                    print(f"{name} service exited ({service.returncode}); ending this episode.", flush=True)
                    temporary = output / ".infrastructure_error.tmp"
                    temporary.write_text(json.dumps({"service": name, "returncode": service.returncode}) + "\n")
                    temporary.replace(output / "infrastructure_error.json")
                    if process.returncode is None:
                        process.terminate()
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                    return 2
            if services and inference_done is not None and inference_done.exists():
                print("Inference finished; releasing GPU services during CPU output finalization.", flush=True)
                stop_services([service for _, service in services])
                services = ()
            try:
                stat = manifest.stat()
                version = (stat.st_ino, stat.st_mtime_ns)
                if not reported and version != last_version:
                    steps = json.loads(manifest.read_bytes())["steps"]
                    last_version = version
                    if steps:
                        state = steps[-1]
                        flags = (state["terminated"], state["truncated"])
                        if all(type(flag) is bool for flag in flags) and any(flags):
                            verdict = "success" if state["terminated"] else "truncated"
                            elapsed = time.monotonic() - started
                            print(f"LIBERO {verdict} at step {state['step_idx']} "
                                  f"({elapsed:.1f}s since planner launch).", flush=True)
                            reported = True
            except (OSError, ValueError, KeyError, TypeError):
                # The final verifier handles missing or invalid artifacts.
                pass
            if process.returncode is not None:
                return process.returncode
    except BaseException:
        process.kill()
        process.wait()
        raise


def check_starting_services(services):
    for name, service in services:
        code = service.poll()
        if code is not None:
            raise RuntimeError(f"{name} service exited ({code}) during startup. See {name}_server.log.")


def wait_for_endpoint(log_path, services):
    deadline = time.monotonic() + 300
    with log_path.open(errors="replace") as log:
        while time.monotonic() < deadline:
            check_starting_services(services)
            for line in log:
                match = re.search(r"RPC server listening on (http://127\.0\.0\.1:\d+)", line)
                if match:
                    return match.group(1)
            time.sleep(0.5)
    raise TimeoutError(f"Service startup timed out. See {log_path}")


def loopback_url(value):
    url = urlsplit(value)
    if (url.scheme != "http" or url.hostname not in {"127.0.0.1", "::1", "localhost"}
            or url.username or url.password or url.query or url.fragment or url.path.rstrip("/") != "/v1"):
        raise argparse.ArgumentTypeError("Expected a local OpenAI-compatible URL such as http://127.0.0.1:18938/v1")
    return value.rstrip("/")


def wait_for_qwen(url, process, services):
    local_http = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + (900 if process else 300)
    while time.monotonic() < deadline:
        check_starting_services(services)
        try:
            with local_http.open(url + "/models", timeout=5) as response:
                models = json.load(response)["data"]
        except (URLError, TimeoutError):
            time.sleep(1)
            continue
        for model in models:
            if model["id"] == QWEN_MODEL:
                return model
        raise ValueError(f"{url} does not serve {QWEN_MODEL}")
    raise TimeoutError(f"No ready local Qwen endpoint at {url}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="libero_object_swap")
    parser.add_argument("--task", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-episode-steps", type=int, default=10000,
                        help="Environment action budget, shared by direct and Harness modes.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--planner", choices=["qwen", "codex", "pi05"], default="qwen",
                        help="Use a Harness planner or execute the frozen pi05 policy directly.")
    parser.add_argument("--single-gpu", metavar="N", type=int,
                        help="Place all services started by this run on physical GPU N. "
                             "For a newly started Qwen, default QWEN_GPU_MEMORY_UTILIZATION to 0.76.")
    parser.add_argument("--qwen-url", type=loopback_url,
                        help="Reuse a running local Qwen server on its existing GPU. Otherwise start one for this episode.")
    parser.add_argument("--planner-timeout-s", type=int, default=1200)
    args = parser.parse_args()
    if args.qwen_url and args.planner != "qwen":
        parser.error("--qwen-url requires --planner qwen")
    if args.single_gpu is not None and args.single_gpu < 0:
        parser.error("--single-gpu requires a nonnegative physical GPU index")
    if args.max_episode_steps < 1:
        parser.error("--max-episode-steps must be positive")
    label = f"{args.planner}_{args.suite}_t{args.task}_s{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output = (args.output_dir or RUNS / label).resolve()
    output.mkdir(parents=True, exist_ok=False)
    print(f"Episode output: {output}", flush=True)
    env = dict(os.environ, SUITE=args.suite, TASK=str(args.task), SEED=str(args.seed),
               LIBERO_TYPE="pro", HF_HUB_OFFLINE="1", MAX_STEPS=str(args.max_episode_steps),
               RPENT_PLANNER=args.planner)
    if args.single_gpu is not None:
        gpu = str(args.single_gpu)
        env.update(SIM_GPU=gpu, SAM3_GPU=gpu, VLA_GPU=gpu)
        # Let RPent resolve the EGL device matching the selected CUDA ordinal.
        env.pop("MUJOCO_EGL_DEVICE_ID", None)
        if args.planner == "qwen" and not args.qwen_url:
            env["QWEN_GPU"] = gpu
            env["QWEN_GPU_MEMORY_UTILIZATION"] = env.get("QWEN_GPU_MEMORY_UTILIZATION") or "0.76"
    services = {"env": ("start_sim.sh", "ENV_PORT"), "vla": ("start_vla.sh", "VLA_PORT")}
    if args.planner != "pi05":
        services["sam3"] = ("start_sam3.sh", "SAM3_PORT")
    with ExitStack() as logs, ExitStack() as cleanup:
        inference_done = None
        if args.planner in {"qwen", "pi05"}:
            signal_dir = logs.enter_context(tempfile.TemporaryDirectory(prefix="rpent-episode-"))
            inference_done = Path(signal_dir) / "inference_done"
            env["RPENT_INFERENCE_DONE_FILE"] = str(inference_done)
        owned = []
        cleanup.callback(stop_services, owned)
        qwen_url = args.qwen_url
        qwen_process = None
        if args.planner == "qwen" and not qwen_url:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                qwen_port = sock.getsockname()[1]
            qwen_url = f"http://127.0.0.1:{qwen_port}/v1"
            log = logs.enter_context((output / "qwen_server.log").open("w"))
            qwen_process = subprocess.Popen(
                ["bash", str(HERE / "start_qwen.sh")], env={**env, "QWEN_PORT": str(qwen_port)},
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
            owned.append(qwen_process)
        processes = {}
        for name, (script, port_var) in services.items():
            log_path = output / f"{name}_server.log"
            log = logs.enter_context(log_path.open("w"))
            process = subprocess.Popen(
                ["bash", str(HERE / script)], env={**env, port_var: "0"},
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
            owned.append(process)
            processes[name] = (process, log_path)
        watched = [(name, process) for name, (process, _) in processes.items()]
        if qwen_process:
            watched.append(("qwen", qwen_process))
        if qwen_url:
            model_info = wait_for_qwen(qwen_url, qwen_process, watched)
            details = {"local_endpoint": qwen_url, "served_model": model_info,
                       "qwen_server_owner": "external", "qwen_gpu": None,
                       "qwen_gpu_memory_utilization": None}
            if qwen_process is not None:
                details.update(qwen_server_owner="launcher", qwen_gpu=env.get("QWEN_GPU") or "4",
                               qwen_gpu_memory_utilization=float(env.get("QWEN_GPU_MEMORY_UTILIZATION") or "0.90"))
            planner_options = ["--planner", "api", "--model", QWEN_MODEL, "--base-url", qwen_url]
        elif args.planner == "codex":
            details = None
            planner_options = ["--planner", "codex", "--model", CODEX_MODEL]
        else:
            details = None
            planner_options = []
        record_configuration(output, args.suite, args.task, args.seed, args.planner,
                             args.planner_timeout_s, details, env=env)
        script = "run_direct.py" if args.planner == "pi05" else f"run_{args.planner}.py"
        command = [str(HERE / ".venv-planner/bin/python"), "-u", str(HERE / script)]
        if args.planner != "pi05":
            command.extend(["--env", "libero", "--libero-type", "pro", *planner_options,
                            "--planner-timeout-s", str(args.planner_timeout_s), "--max-turns", "100"])
        command.extend([
            "--max-episode-steps", str(args.max_episode_steps),
            "--suite", args.suite, "--task", str(args.task), "--seed", str(args.seed),
            "--output-dir", str(output),
        ])
        for name, (_, log_path) in processes.items():
            command.extend([f"--{name}-endpoint", wait_for_endpoint(log_path, watched)])
        returncode = run_planner(command, env, output, watched, inference_done)
    if args.planner == "pi05":
        return returncode
    if returncode and not (output / "states.json").exists():
        return 2
    return subprocess.call([sys.executable, str(HERE / "verify_episode.py"),
                            str(output), "--output", str(output / "summary.json")])


if __name__ == "__main__":
    def exit_on_signal(signum, frame):
        raise SystemExit(128 + signum)

    for shutdown_signal in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(shutdown_signal, exit_on_signal)
    raise SystemExit(main())
