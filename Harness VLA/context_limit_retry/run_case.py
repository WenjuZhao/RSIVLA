"""Run the isolated Object-Swap retry on one idle candidate GPU."""

import argparse
import os
from pathlib import Path
import sys
import tempfile
import time


HERE = Path(__file__).resolve().parent
REPRODUCTION = HERE / "reproduction"
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "reproduction"))
from run_paired import gpu_available, policy_notices, try_lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs="+", type=int, required=True,
                        help="Physical GPU indices available to this evaluation.")
    args = parser.parse_args()
    if any(gpu < 0 for gpu in args.gpus) or len(set(args.gpus)) != len(args.gpus):
        parser.error("GPU indices must be distinct and nonnegative")
    launcher = REPRODUCTION / "run_one.py"
    python = REPRODUCTION / ".venv-planner/bin/python"
    if not launcher.is_file() or not os.access(python, os.X_OK):
        parser.error("The isolated reproduction directory or planner Python is missing")

    locks = Path("/tmp") / f"rpent-gpu-locks-{os.getuid()}"
    locks.mkdir(exist_ok=True, mode=0o700)
    notices = policy_notices()
    print(f"Waiting for an idle GPU among {args.gpus}.", flush=True)
    while True:
        if policy_notices() != notices:
            raise SystemExit("GPU policy notices changed while waiting for a card.")
        for gpu in args.gpus:
            lock = try_lock(locks / f"gpu-{gpu}.lock")
            if lock is None:
                continue
            with lock:
                if not gpu_available(gpu, "qwen"):
                    continue
                if policy_notices() != notices:
                    raise SystemExit("GPU policy notices changed before launch.")
                runs = HERE / "runs"
                runs.mkdir(exist_ok=True)
                attempt = Path(tempfile.mkdtemp(prefix="object_swap_t1_s3_", dir=runs))
                command = [str(python), "-u", "-B", str(launcher), "--single-gpu", str(gpu),
                           "--planner", "qwen", "--suite", "libero_object_swap", "--task", "1",
                           "--seed", "3", "--max-episode-steps", "10000",
                           "--output-dir", str(attempt / "episode")]
                message = f"GPU {gpu}, PID {os.getpid()}, attempt {attempt}"
                print(message, flush=True)
                with (attempt / "launcher.log").open("x") as log:
                    print(message, file=log, flush=True)
                    os.dup2(log.fileno(), sys.stdout.fileno())
                    os.dup2(log.fileno(), sys.stderr.fileno())
                # run_one keeps the flock across exec and cleans up its own service groups.
                os.set_inheritable(lock.fileno(), True)
                os.execv(str(python), command)
        time.sleep(3)


if __name__ == "__main__":
    main()
