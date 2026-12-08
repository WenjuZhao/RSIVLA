"""Check that an idle LIBERO renderer releases its selected GPU without changing the scene."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
from PIL import Image

from run_one import wait_for_endpoint
from sim_render_idle import IDLE_SECONDS


HERE = Path(__file__).resolve().parent
ARCHIVE = (Path("/disk1/wjzh/LLMDM/runs/harness-vla/formal_object_40pairs_20261123")
           / "libero_object_swap/task-0_seed-3/pi05/attempt-0001/episode/agentview_policy.png/00.png")
META = {"suite": "libero_object_swap", "task": 0, "seed": 3, "max_episode_steps": 10000}
MEMORY_TOLERANCE_MIB = 16


def output(*command):
    return subprocess.check_output(command, text=True, timeout=12).strip()


def gpu_sample(gpu):
    used, utilization = map(int, output("nvidia-smi", "-i", str(gpu),
        "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits").split(","))
    compute = output("nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid",
                     "--format=csv,noheader,nounits")
    compute_pids = [] if compute in {"", "No running processes found"} else [int(p) for p in compute.splitlines()]
    monitor = output("nvidia-smi", "pmon", "-i", str(gpu), "-c", "1", "-s", "m")
    rows = [line.split() for line in monitor.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if not rows or any(row[0] != str(gpu) or len(row) < 3 for row in rows):
        raise RuntimeError(f"Cannot verify graphics clients with nvidia-smi pmon: {monitor}")
    pids = set(compute_pids)
    pids.update(int(row[1]) for row in rows if row[1] != "-")
    return {"memory_mib": used, "utilization_pct": utilization, "gpu_pids": sorted(pids)}


def members(process):
    if process.poll() is not None:
        raise RuntimeError(f"Simulation service exited with code {process.returncode}")
    return {int(row) for row in output("ps", "--sid", str(process.pid), "-o", "pid=").splitlines()}


def require_idle_gpu(sample):
    if sample["gpu_pids"] or sample["utilization_pct"] > 5 or sample["memory_mib"] > 1024:
        raise RuntimeError("Selected GPU is occupied. Skipping validation.")


def observe(client):
    raw = client.raw_obs()
    values = {k: np.asarray(raw[k]) for k in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")}
    for camera in ("agentview", "robot0_eye_in_hand"):
        rgb, depth = client.render_camera(camera, 1024, 1024, depth=True)
        rgb, depth = np.asarray(rgb), np.asarray(depth)
        if (rgb.shape != (1024, 1024, 3) or rgb.dtype != np.uint8 or depth.shape[:2] != rgb.shape[:2]
                or not np.isfinite(depth).all() or np.ptp(depth) == 0):
            raise ValueError(f"Invalid RGB or depth for camera {camera}")
        values[f"{camera}_rgb"], values[f"{camera}_depth"] = rgb, depth
    return values


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


@contextmanager
def owned_simulator(gpu, directory, meta=META):
    """Start an isolated production simulator. Yield its once-reset client and service process."""
    sys.path.insert(0, str(HERE.parent / "RPent"))
    from robots.libero.env_client import LiberoEnvClient
    from rpent.utils.http_rpc import HttpRpcClient

    env = dict(os.environ, SIM_GPU=str(gpu), ENV_PORT="0", SUITE=meta["suite"],
               TASK=str(meta["task"]), SEED=str(meta["seed"]), MAX_STEPS=str(meta["max_episode_steps"]))
    env.pop("MUJOCO_EGL_DEVICE_ID", None)
    log_path = directory / "env_server.log"
    with log_path.open("x") as log:
        process = subprocess.Popen(["bash", str(HERE / "start_sim.sh")], env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        endpoint = wait_for_endpoint(log_path, [("env", process)])
        rpc = HttpRpcClient(endpoint)
        client = LiberoEnvClient(rpc, expected_meta=meta)
        yield client, process
        rpc.call("shutdown", timeout_s=5)
        if process.wait(timeout=12) != 0:
            raise RuntimeError("Simulator exited abnormally after shutdown")
    finally:
        # Even if the leader has already exited, clean up any surviving simulation children.
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def verify(gpu, directory, report):
    with Image.open(ARCHIVE) as frame:
        expected_image = np.asarray(frame.convert("RGB"))
    baseline = report["baseline"] = gpu_sample(gpu)
    require_idle_gpu(baseline)
    with owned_simulator(gpu, directory) as (client, process):
        observation, _ = client.reset()  # Both evaluation arms reset twice before recording their first frame.
        rgb = np.asarray(observation["main_images"])
        report["archive_rgb_sha256"], report["policy_rgb_sha256"] = digest(expected_image), digest(rgb)
        if rgb.dtype != expected_image.dtype or not np.array_equal(rgb, expected_image):
            raise RuntimeError("Initial policy RGB differs from the archived scene")

        before = observe(client)
        owned = members(process)
        active = report["rendering"] = gpu_sample(gpu)
        report["simulator_pids"] = sorted(owned)
        if len(owned) < 2 or set(active["gpu_pids"]) - owned:
            raise RuntimeError("Expected an exclusive GPU and a live simulator worker during rendering")
        if not active["gpu_pids"] and active["memory_mib"] <= baseline["memory_mib"] + MEMORY_TOLERANCE_MIB:
            raise RuntimeError("Cannot confirm rendering occurred on the selected GPU")
        # No RPC, simulation actions, or GPU work during this interval.
        wait = IDLE_SECONDS + 3
        time.sleep(wait)
        report["idle_wait_s"] = wait
        idle = report["idle"] = gpu_sample(gpu)
        idle_pids = members(process)
        if not owned.issubset(idle_pids):
            raise RuntimeError("A simulation process disappeared during the idle interval")
        if set(idle["gpu_pids"]) - idle_pids:
            raise RuntimeError("Another job acquired the selected GPU during validation")
        if idle["gpu_pids"] or idle["memory_mib"] > baseline["memory_mib"] + MEMORY_TOLERANCE_MIB:
            raise RuntimeError("The idle simulator still owns GPU resources")

        after = observe(client)
        report["comparison"] = {key: {"same": bool(array.dtype == after[key].dtype
                                                  and np.array_equal(array, after[key])),
                                       "sha256_before": digest(array), "sha256_after": digest(after[key])}
                                for key, array in before.items()}
        if not all(row["same"] for row in report["comparison"].values()):
            raise RuntimeError("The camera observations or robot state changed over the idle interval")
        observation, _, term, trunc, _ = client.step(np.array([0.3, 0, 0, 0, 0, 0, -1], dtype=np.float32))
        shift = np.asarray(client.raw_obs()["robot0_eef_pos"]) - after["robot0_eef_pos"]
        report["post_idle_step"] = {"eef_delta_m": shift.tolist(), "terminated": bool(term),
                                    "truncated": bool(trunc), "policy_rgb_sha256": digest(observation["main_images"])}
        if bool(term) or bool(trunc) or not np.isfinite(shift).all() or not np.any(shift):
            raise RuntimeError("Post-idle action failed to move the robot in the live episode")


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
        parser.exit(2, "Validation already has output here. Use a fresh directory.\n")
    report = {"gpu": args.gpu, "scene": META, "archive": str(ARCHIVE), "passed": False,
              "memory_tolerance_mib": MEMORY_TOLERANCE_MIB,
              "started_utc": datetime.now(timezone.utc).isoformat()}
    try:
        verify(args.gpu, args.output_dir, report)
        report["passed"] = True
    except (Exception, KeyboardInterrupt) as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    temporary = args.output_dir / ".result.tmp"
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(target)
    print(f"{target}: {'passed' if report['passed'] else report['error']}", flush=True)
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    raise SystemExit(main())
