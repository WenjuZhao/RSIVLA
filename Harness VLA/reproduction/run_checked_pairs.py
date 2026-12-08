"""Qualify the NVIDIA renderer on an idle card before dispatching paired episodes."""

import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from run_paired import gpu_available, policy_notices, protocol_identity, protocol_matches, try_lock, utc_now, write_json
from validate_sim_idle import gpu_sample


HERE = Path(__file__).resolve().parent


def record(root, phase, detail):
    stamp = utc_now()
    write_json(root / "qualification.json", {"updated_utc": stamp, "phase": phase, "detail": detail})
    print(f"{stamp} {phase}: {detail}", flush=True)


def qualify(root, gpu, notices, protocol):
    for label, script in (("短时释放验证", "validate_sim_idle.py"), ("既有长轨迹回放", "validate_sim_replay.py")):
        if policy_notices() != notices or not protocol_matches(protocol):
            raise RuntimeError("验收期间资源通知或评测配置发生变化。")
        folder = root / Path(script).stem
        folder.mkdir(exist_ok=False)
        record(root, label, f"GPU {gpu}。记录保存在 {folder.name}。")
        with (folder / "launcher.log").open("x") as log:
            process = subprocess.Popen([str(HERE / ".venv-planner/bin/python"), "-u", "-B", str(HERE / script),
                                        "--gpu", str(gpu), "--output-dir", str(folder)],
                                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            try:
                while process.poll() is None:
                    if policy_notices() != notices:
                        raise RuntimeError("收到新的资源管理通知。")
                    time.sleep(2)
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
            if process.returncode != 0:
                raise RuntimeError(f"{label}退出码 {process.returncode}，诊断见 {folder}。")


def run(root, gpus):
    root = root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    lock = try_lock(root / "qualification.lock")
    if lock is None:
        raise RuntimeError("该目录已有验收任务。")
    with lock:
        if (root / "qualification.json").exists() or (root / "plan.json").exists():
            raise ValueError("请为单次验收使用新的结果目录。")
        try:
            notices = policy_notices()
            protocol = protocol_identity()
            locks = Path("/tmp") / f"rpent-gpu-locks-{os.getuid()}"
            locks.mkdir(mode=0o700, exist_ok=True)
            record(root, "等待空闲 GPU", f"候选卡 {gpus}。等待进程仅使用 CPU。")
            selected = None
            while selected is None:
                if policy_notices() != notices:
                    raise RuntimeError("收到新的资源管理通知。")
                for gpu in gpus:
                    gpu_lock = try_lock(locks / f"gpu-{gpu}.lock")
                    if gpu_lock is None:
                        continue
                    with gpu_lock:
                        if not gpu_available(gpu, "qwen") or gpu_sample(gpu)["gpu_pids"]:
                            continue
                        selected = gpu
                        qualify(root, gpu, notices, protocol)
                    break
                if selected is None:
                    time.sleep(20)
            if policy_notices() != notices or not protocol_matches(protocol):
                raise RuntimeError("正式派发前资源通知或评测配置发生变化。")
            record(root, "两项验收通过", "正式配对的进度由同目录的 progress.md 和 progress.json 更新。")
        except (KeyboardInterrupt, Exception) as exc:
            record(root, "已停止", str(exc) or "收到中断信号。")
            raise
    command = [sys.executable, "-u", "-B", str(HERE / "run_paired.py"), "--gpus", *map(str, gpus),
               "--auto-balance", "--seed-waves", "--first-harness-alone", "--seeds", "3", "4", "--suites", "libero_object_task",
               "libero_object_swap", "--tasks", *map(str, range(10)), "--max-episode-steps", "10000",
               "--output-dir", str(root)]
    os.execv(sys.executable, command)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", required=True)
    args = parser.parse_args()
    if min(args.gpus) < 0 or len(set(args.gpus)) != len(args.gpus):
        parser.error("GPU indices must be distinct and nonnegative")

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupted)
    run(args.output_dir, args.gpus)
