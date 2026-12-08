"""Schedule fresh, seeded evaluations of the four original arms on the paired scenes."""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
REPRODUCTION = ROOT / "Harness VLA/context_limit_retry/reproduction"
HISTORICAL = ROOT / "scheme5/results/plan.json"
PLANNER = REPRODUCTION / ".venv-planner/bin/python"
ENTRY = {1: ROOT / "speedup/run_fast.py", **dict.fromkeys((2, 3, 4), ROOT / "qwen_terminal/run_native.py")}
SCENE_LOCKS = Path("/tmp") / f"rsivla-repro-{os.getuid()}"
GPU_LOCKS = Path("/tmp") / f"rpent-gpu-locks-{os.getuid()}"
sys.path.insert(0, str(REPRODUCTION))
import run_paired as paired  # noqa: E402 - use the frozen harness admission and output helpers


@dataclass(frozen=True)
class Cell:
    scene: str
    arm: int
    suite: str
    task: int
    seed: int
    rgb: str

    @property
    def key(self):
        return f"{self.scene}/arm-{self.arm}"


@dataclass
class Job:
    cell: Cell
    process: subprocess.Popen
    attempt: Path


def read(path):
    return json.loads(path.read_bytes())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(args):
    cases = read(HISTORICAL)["cases"]
    if len(cases) != 200:
        raise ValueError(f"Expected the original 200 paired scenes, found {len(cases)}")
    cells = []
    for index, (scene, case) in enumerate(cases.items()):
        if scene != f"{case['suite']}_{case['task']}_{case['seed']}":
            raise ValueError(f"Scene identity differs in {scene}")
        bank = HISTORICAL.parent / "banks" / case["bank"]
        if sha256(bank) != bank.stem:
            raise ValueError(f"Changed pre-episode memory for {scene}")
        for offset in range(4):
            arm = (index + offset) % 4 + 1
            cells.append(Cell(scene, arm, case["suite"], case["task"], case["seed"], case["rgb"]))

    sources = [
        *sorted((ROOT / "reproducible").glob("*.py")),
        ROOT / "reproducible/bootstrap/sitecustomize.py",
        *sorted((ROOT / "speedup").glob("*.py")),
        ROOT / "speedup/vla-python.sh",
        *[ROOT / "qwen_terminal" / name for name in ("run_native.py", "episode.py", "native_stop.py")],
        ROOT / "object_lan_object_seeds3-7/worker/planner_memory.py",
    ]
    plan = {
        "historical_plan_sha256": sha256(HISTORICAL),
        "archive": str(args.archives),
        "master_seed": args.master_seed,
        "repeats_per_cell": args.repeats,
        "scenes": list(cases),
        "coordinator_sha256": sha256(Path(__file__)),
        "max_attempts": args.max_attempts,
        "arms": [1, 2, 3, 4],
        "watchdog_s": 1200,
        "code": {str(p.relative_to(ROOT)): sha256(p) for p in sources},
    }
    return cells, plan


def score(cell, attempt, args):
    """The cell launcher publishes 'complete' only after checking runtime evidence."""
    archive = attempt / "cell"
    if not (archive / "status.json").is_file():
        return None
    status = read(archive / "status.json")
    if status.get("status") != "complete":
        if status.get("status") != "unverified":
            return None
        # A full-budget timeout is the outcome of this seeded trial. Replaying it
        # immediately would bias the campaign towards trials finishing sooner.
        for run in sorted(archive.glob("run-*")):
            summary_file = run / "episode/summary.json"
            if not summary_file.is_file():
                continue
            summary = read(summary_file)
            watchdog = f"{run / 'episode'}: planner watchdog interrupted this trajectory"
            if "time budget" in summary.get("reason", "") or watchdog in status.get("reason", ""):
                protocol = read(run / "protocol.json")
                if (
                    protocol["master_seed"],
                    protocol["arm"],
                    protocol["suite"],
                    protocol["task"],
                    protocol["scene_seed"],
                    summary.get("initial_rgb_sha256"),
                ) == (args.master_seed, cell.arm, cell.suite, cell.task, cell.seed, cell.rgb):
                    return {
                        "verdict": "inconclusive",
                        "reason": "planner_watchdog",
                        "archive": str(archive),
                        "run_id": read(run / "run.json")["run_id"],
                        "gpu": protocol["gpu"],
                        "verified": False,
                    }
        return None
    protocol = read(archive / "protocol.json")
    expected = (cell.arm, cell.suite, cell.task, cell.seed, args.master_seed, cell.rgb)
    actual = tuple(
        protocol[k] for k in ("arm", "suite", "task", "scene_seed", "master_seed", "historical_initial_rgb")
    )
    if (
        actual != expected
        or status["completed"] != status["planned"]
        or status["completed"] != args.repeats
        or (args.repeats > 1 and not status["verified"])
    ):
        raise ValueError(f"Completed archive disagrees with the batch plan: {archive}")
    run = archive / "run-1"
    summary = read(run / "episode/summary.json")
    if summary["initial_rgb_sha256"] != cell.rgb or summary["verdict"] not in ("success", "failure"):
        raise ValueError(f"Invalid score in {run}")
    return {
        "verdict": summary["verdict"],
        "archive": str(archive),
        "run_id": read(run / "run.json")["run_id"],
        "gpu": protocol["gpu"],
        "independent_runs": status["completed"],
        "verified": status["verified"],
    }


def admission_race(attempt):
    log = (attempt / "launch.log").read_text(errors="replace")[-1600:]
    return "is already occupied" in log or "Another run owns" in log


def available_lock(path):
    # The single-cell launcher takes the authoritative lock across the run.
    if not path.is_file():
        return True
    lock = paired.try_lock(path)
    if lock is None:
        return False
    lock.close()
    return True


def launch(cell, gpu, folder, args, controller):
    attempts = sorted(folder.glob("attempt-*"))
    number = int(attempts[-1].name.split("-")[1]) + 1 if attempts else 1
    attempt = folder / f"attempt-{number:04d}"
    attempt.mkdir(parents=True)
    command = [
        str(PLANNER),
        "-u",
        "-B",
        str(ENTRY[cell.arm]),
        "--arm",
        str(cell.arm),
        "--suite",
        cell.suite,
        "--task",
        str(cell.task),
        "--seed",
        str(cell.seed),
        "--master-seed",
        str(args.master_seed),
        "--repeats",
        str(args.repeats),
        "--gpu",
        str(gpu),
        "--output",
        str(attempt / "cell"),
    ]
    with (attempt / "launch.log").open("x") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            pass_fds=(controller.fileno(),),
            start_new_session=True,
        )
    print(paired.utc_now(), "started", cell.key, f"GPU {gpu}, PID {process.pid}", flush=True)
    return Job(cell, process, attempt)


def recover(cells, args):
    scores, failures = {}, Counter()
    for cell in cells:
        for attempt in sorted((args.archives / cell.key).glob("attempt-*")):
            result = score(cell, attempt, args)
            if result is not None:
                if cell.key in scores:
                    raise ValueError(f"Multiple complete attempts for {cell.key}")
                scores[cell.key] = result
            elif (attempt / "launch.log").is_file() and not admission_race(attempt):
                failures[cell.key] += 1
    return scores, failures


def schedule(cells, args, controller):
    scores, failures = recover(cells, args)
    active = {}
    started = paired.utc_now()
    state = "running"
    detail = ""

    def publish():
        counts = {}
        unscored = [c.key for c in cells if c.key not in scores and failures[c.key] >= args.max_attempts]
        outcomes = scores.copy()
        for key in unscored:
            outcomes[key] = {
                "verdict": "inconclusive",
                "reason": "infrastructure_attempts_exhausted",
                "archive": str(args.archives / key),
                "attempts": failures[key],
                "verified": False,
            }
        for arm in range(1, 5):
            results = Counter(outcomes[c.key]["verdict"] for c in cells if c.arm == arm and c.key in outcomes)
            counts[str(arm)] = {
                verdict: results[verdict] for verdict in ("success", "failure", "inconclusive")
            }
        scored = sum(x["verdict"] in ("success", "failure") for x in outcomes.values())
        progress = {
            "status": state,
            "detail": detail,
            "updated_at": paired.utc_now(),
            "session_started_at": started,
            "planned": len(cells),
            "assessed": len(outcomes),
            "scored": scored,
            "by_arm": counts,
            "unscored_after_retries": unscored,
            "active": {
                str(gpu): {"cell": job.cell.key, "pid": job.process.pid, "attempt": str(job.attempt)}
                for gpu, job in active.items()
            },
            "archive": str(args.archives),
        }
        paired.write_json(args.output / "results.json", outcomes)
        paired.write_json(args.output / "progress.json", progress)

    def record(job):
        result = score(job.cell, job.attempt, args)
        if result is not None:
            scores[job.cell.key] = result
        elif not admission_race(job.attempt):
            failures[job.cell.key] += 1

    try:
        while True:
            for gpu, job in list(active.items()):
                if job.process.poll() is not None:
                    record(job)
                    del active[gpu]
            busy_scenes = {job.cell.scene for job in active.values()}
            pending = [c for c in cells if c.key not in scores and failures[c.key] < args.max_attempts]
            if not pending and not active:
                state = "complete" if len(scores) == len(cells) else "finished_with_unscored"
                break
            free = min(shutil.disk_usage(path).free for path in (args.archives, Path("/tmp"), args.output))
            if free < args.reserve_gib * 2**30:
                detail = f"Waiting for active runs to finish. Lowest free space is {free / 2**30:.1f} GiB."
                if not active:
                    state = "paused_low_disk"
                    break
            else:
                detail = ""
                for gpu in args.gpus:
                    if gpu in active or not available_lock(GPU_LOCKS / f"gpu-{gpu}.lock"):
                        continue
                    cell = next(
                        (
                            c
                            for c in pending
                            if c.scene not in busy_scenes
                            and available_lock(SCENE_LOCKS / c.scene / "scene.lock")
                        ),
                        None,
                    )
                    if cell is None or not paired.gpu_available(gpu, "pi05" if cell.arm == 1 else "qwen"):
                        continue
                    active[gpu] = launch(cell, gpu, args.archives / cell.key, args, controller)
                    busy_scenes.add(cell.scene)
            publish()
            time.sleep(12)
    except BaseException as exc:
        state, detail = "paused", f"{type(exc).__name__}: {exc}"
        raise
    finally:
        for job in active.values():
            if job.process.poll() is None:
                job.process.terminate()
        for job in active.values():
            job.process.wait()
            record(job)
        active.clear()
        publish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New lightweight campaign directory")
    parser.add_argument(
        "--archives", type=Path, help="New private directory for the complete raw cell archives"
    )
    parser.add_argument("--gpus", nargs="+", type=int, default=[4, 5, 6, 7])
    parser.add_argument("--master-seed", type=int, default=20261128)
    parser.add_argument("--repeats", type=int, default=1, help="Independent repeats per arm and scene")
    parser.add_argument("--max-attempts", type=int, default=2, help="Maximum non-admission attempts per cell")
    parser.add_argument(
        "--reserve-gib", type=float, default=4, help="Pause dispatch below this free disk space"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--plan-only", action="store_true", help="Check all inputs and print the plan without writing"
    )
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.archives = (args.archives or args.output / "cells").resolve()
    if (
        min(args.gpus) < 0
        or len(args.gpus) != len(set(args.gpus))
        or args.repeats < 1
        or args.max_attempts < 1
        or not 0 <= args.master_seed < 2**32
        or not args.reserve_gib > 0
        or args.output.is_relative_to(args.archives)
    ):
        parser.error("Invalid GPU, run budget, or archive location.")
    cells, plan = prepare(args)
    if args.plan_only:
        print(
            json.dumps(
                {
                    **{k: v for k, v in plan.items() if k not in ("code", "scenes")},
                    "scenes": len(plan["scenes"]),
                    "cells": len(cells),
                    "gpus": args.gpus,
                },
                indent=2,
            )
        )
        return
    if args.resume:
        if read(args.output / "plan.json") != plan or not args.archives.is_dir():
            parser.error("The saved campaign plan, archive location or evaluation code differs.")
    else:
        if args.output.exists() or args.archives.exists():
            parser.error(
                "Fresh runs require new directories for the campaign and archives. Use --resume to continue."
            )
        args.output.mkdir(mode=0o700, parents=True)
        args.archives.mkdir(mode=0o700, parents=True)
    controller = paired.try_lock(args.output / "coordinator.lock")
    if controller is None:
        raise RuntimeError("This campaign already has an active coordinator or cell launcher")
    with controller:
        if not args.resume:
            paired.write_json(args.output / "plan.json", plan)
        schedule(cells, args, controller)


if __name__ == "__main__":

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    main()
