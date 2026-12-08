"""Run paired LIBERO evaluations with two independent, initially empty RSI memories."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

import run_batch as base
from online_memory import WaveMemory, digest, save_immutable

HERE = Path(__file__).resolve().parent
SCENES = HERE / "scenes.json"
ENTRY = HERE / "online_episode.py"


def load_cells():
    scenes = base.read(SCENES)["scenes"]
    if len(scenes) != 200:
        raise ValueError("Expected 200 paired scenes")
    cells = []
    for index, row in enumerate(scenes):
        block = index // 100
        suite_pair = (("task", "swap"), ("lan", "object"))[block]
        suite, task, seed = "libero_object_" + suite_pair[index % 2], index // 2 % 10, 3 + index % 100 // 20
        rgb = row["rgb"]
        if (
            set(row) != {"suite", "task", "seed", "rgb"}
            or (suite, task, seed) != (row["suite"], row["task"], row["seed"])
            or len(bytes.fromhex(rgb)) != 32
        ):
            raise ValueError(f"Unexpected scene definition or wave at {index + 1}")
        scene = f"{suite}_{task}_{seed}"
        for arm in range(1, 5):
            cells.append(base.Cell(scene, arm, suite, task, seed, rgb))
    return cells


def plan_for(args):
    sources = [
        SCENES,
        HERE / "reference_protocol.sha256",
        Path(__file__),
        HERE / "run_batch.py",
        HERE / "online_memory.py",
        ENTRY,
        HERE / "episode.py",
        *sorted((base.ROOT / "reproducible").glob("*.py")),
        base.ROOT / "reproducible/bootstrap/sitecustomize.py",
        *sorted((base.ROOT / "speedup").glob("*.py")),
        base.ROOT / "speedup/vla-python.sh",
        *[base.ROOT / "qwen_terminal" / name for name in ("run_native.py", "episode.py", "native_stop.py")],
        base.ROOT / "object_lan_object_seeds3-7/worker/planner_memory.py",
        base.ROOT / "Harness VLA/rsi_eval/reflection.py",
        base.ROOT / "Harness VLA/rsi_eval/memory.py",
    ]
    return {
        "method": "online_rsi_from_empty_v1",
        "archive": str(args.archives),
        "master_seed": args.master_seed,
        "arms": [1, 2, 3, 4],
        "repeats_per_cell": 1,
        "watchdog_s": 1200,
        "max_attempts": args.max_attempts,
        "waves": 100,
        "scenes_per_wave": 2,
        "initial_memory": {"task": [], "action": []},
        "source_sha256": {str(p.relative_to(base.ROOT)): base.sha256(p) for p in sources},
    }


class Campaign:
    def __init__(self, args, cells, controller):
        self.args, self.cells, self.controller = args, cells, controller
        self.active = {}
        self.results = {}
        self.failures = Counter()
        self.memory = {
            arm: WaveMemory(args.output / "memory" / f"arm-{arm}", arm, [c for c in cells if c.arm == arm])
            for arm in (3, 4)
        }
        self.started = base.paired.utc_now()
        if args.resume:
            for cell in cells:
                for attempt in sorted((args.archives / cell.key).glob("attempt-*")):
                    self.record(cell, attempt)
        self.advance()

    def advance(self):
        for state in self.memory.values():
            state.advance(self.results)
            state.audit_frontier(self.results)

    def record(self, cell, attempt):
        # An interrupted mkdir / input publication never ran a planner.
        if not (attempt / "launch.log").is_file():
            return
        env = base.read(attempt / "input.json")
        if env["campaign"] != str(self.args.output) or env["cell"] != cell.key:
            raise ValueError(f"Unrelated attempt: {attempt}")
        snapshot = env["snapshot_sha256"]
        if cell.arm >= 3:
            bank = self.memory[cell.arm].root / f"wave-{env['wave']:03d}.json"
            if env["bank"] != str(bank) or base.sha256(bank) != snapshot:
                raise ValueError(f"Missing or changed campaign input: {attempt}")
        elif snapshot is not None or env["bank"] is not None:
            raise ValueError(f"Baseline received an RSI input: {attempt}")

        result = base.score(cell, attempt, self.args)
        if result is None:
            if (attempt / "interrupted").exists() or base.admission_race(attempt):
                return
            self.failures[cell.key] += 1
            if self.failures[cell.key] < self.args.max_attempts:
                return
            result = {
                "verdict": "inconclusive",
                "reason": "infrastructure_attempts_exhausted",
                "archive": str(attempt / "cell"),
                "attempts": self.failures[cell.key],
                "verified": False,
            }
        if cell.key in self.results:
            raise ValueError(f"Duplicate completed cell: {cell.key}")
        if cell.arm >= 3 and result.get("run_id"):
            path = Path(result["archive"])
            bank = base.read(Path(env["bank"]))
            entries = bank[self.memory[cell.arm].scope]
            expected = "\n".join(
                json.dumps(e, ensure_ascii=False, separators=(",", ":")) for e in entries
            ).encode()
            if (path / "rsi_memory.txt").read_bytes() != expected or base.read(path / "protocol.json")[
                "memory_sha256"
            ] != digest(expected):
                raise ValueError(f"Planner received the wrong memory: {path}")
        self.results[cell.key] = {**result, "wave": env["wave"], "snapshot_sha256": snapshot}

    def candidates(self):
        # Alternate which arm gets the first scene; different arm/scene pairs can run together.
        front = [self.memory[arm].current for arm in (3, 4)]
        learners = []
        for position, order in ((0, (0, 1)), (1, (1, 0))):
            for arm in order:
                if front[arm]:
                    learners.append(front[arm][position])
        if front[0] and front[1] and self.memory[3].wave == self.memory[4].wave:
            learners = [front[0][0], front[1][1], front[0][1], front[1][0]]
        baselines = (c for c in self.cells if c.arm <= 2)
        return [c for c in (*learners, *baselines) if c.key not in self.results]

    def launch(self, cell, gpu):
        args = self.args
        folder = args.archives / cell.key
        prior = sorted(folder.glob("attempt-*"))
        number = 1 + (int(prior[-1].name.split("-")[1]) if prior else 0)
        attempt = folder / f"attempt-{number:04d}"
        attempt.mkdir(parents=True)
        state = self.memory.get(cell.arm)
        bank = state.bank if state else None
        meta = {
            "campaign": str(args.output),
            "cell": cell.key,
            "wave": state.wave + 1 if state else None,
            "bank": str(bank) if bank else None,
            "snapshot_sha256": base.sha256(bank) if bank else None,
        }
        save_immutable(attempt / "input.json", meta)
        command = [
            str(base.PLANNER),
            "-u",
            "-B",
            str(ENTRY),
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
            "1",
            "--gpu",
            str(gpu),
            "--output",
            str(attempt / "cell"),
        ]
        if bank:
            command += ["--bank", str(bank)]
        with (attempt / "launch.log").open("x") as log:
            proc = subprocess.Popen(
                command,
                cwd=base.ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(self.controller.fileno(),),
                env={**os.environ, "FOUR_ARM_ONLINE_ROOT": str(args.output)},
            )
        self.active[gpu] = base.Job(cell, proc, attempt)
        print(base.paired.utc_now(), "started", cell.key, f"GPU {gpu}, PID {proc.pid}", flush=True)

    def dispatch(self):
        candidates = self.candidates()
        busy = {job.cell.scene for job in self.active.values()}
        for gpu in self.args.gpus:
            if gpu in self.active or not base.available_lock(base.GPU_LOCKS / f"gpu-{gpu}.lock"):
                continue
            cell = next(
                (
                    c
                    for c in candidates
                    if c.scene not in busy and base.available_lock(base.SCENE_LOCKS / c.scene / "scene.lock")
                ),
                None,
            )
            if cell and base.paired.gpu_available(gpu, "pi05" if cell.arm == 1 else "qwen"):
                self.launch(cell, gpu)
                busy.add(cell.scene)

    def publish(self, status, detail=""):
        counts = {}
        for arm in range(1, 5):
            items = Counter(
                self.results[c.key]["verdict"] for c in self.cells if c.arm == arm and c.key in self.results
            )
            counts[arm] = {k: items[k] for k in ("success", "failure", "inconclusive")}
        progress = {
            "status": status,
            "detail": detail,
            "planned": len(self.cells),
            "assessed": len(self.results),
            "scored": sum(v["success"] + v["failure"] for v in counts.values()),
            "session_started_at": self.started,
            "updated_at": base.paired.utc_now(),
            "by_arm": counts,
            "memory": {
                s.scope: {"committed_waves": s.wave, "committed_lessons": len(s.lessons)}
                for s in self.memory.values()
            },
            "active": {
                str(g): {"cell": j.cell.key, "pid": j.process.pid, "attempt": str(j.attempt)}
                for g, j in self.active.items()
            },
            "archive": str(self.args.archives),
        }
        base.paired.write_json(self.args.output / "results.json", self.results)
        base.paired.write_json(self.args.output / "progress.json", progress)

    def run(self):
        status, detail = "running", ""
        try:
            while True:
                for gpu, job in list(self.active.items()):
                    if job.process.poll() is not None:
                        del self.active[gpu]
                        self.record(job.cell, job.attempt)
                self.advance()
                if len(self.results) == len(self.cells):
                    status = "complete"
                    break
                free = min(
                    shutil.disk_usage(p).free for p in (self.args.output, self.args.archives, Path("/tmp"))
                )
                if free < self.args.reserve_gib * 2**30:
                    detail = f"Lowest free space {free / 2**30:.1f} GiB"
                    if not self.active:
                        status = "paused_low_disk"
                        break
                else:
                    self.dispatch()
                    detail = ""
                self.publish(status, detail)
                time.sleep(10)
        except BaseException as exc:
            status, detail = "paused", f"{type(exc).__name__}: {exc}"
            raise
        finally:
            for job in self.active.values():
                if job.process.poll() is None:
                    (job.attempt / "interrupted").touch()
                    job.process.terminate()
            for job in self.active.values():
                job.process.wait()
                self.record(job.cell, job.attempt)
            self.active.clear()
            self.publish(status, detail)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--gpus", nargs="+", type=int, default=[4, 5, 6, 7])
    parser.add_argument("--master-seed", type=int, default=20261128)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--reserve-gib", type=float, default=4)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.output, args.archives = args.output.resolve(), args.archives.resolve()
    args.repeats = 1
    if (
        min(args.gpus) < 0
        or len(set(args.gpus)) != len(args.gpus)
        or args.max_attempts < 1
        or not 0 <= args.master_seed < 2**32
        or not args.reserve_gib > 0
        or args.output.is_relative_to(args.archives)
    ):
        parser.error("Invalid device list, run budget, or output/archives location")
    cells, plan = load_cells(), plan_for(args)
    if args.plan_only:
        print(json.dumps({"scenes": len(cells) // 4, "cells": len(cells), **plan}, indent=2))
        return
    if args.resume:
        if base.read(args.output / "plan.json") != plan or not args.archives.is_dir():
            parser.error("Source, schedule, or archive differs from the saved campaign")
    else:
        if args.output.exists() or args.archives.exists():
            parser.error("A fresh online campaign requires dedicated, unused output and archive directories")
        args.output.mkdir(mode=0o700, parents=True)
        args.archives.mkdir(mode=0o700, parents=True)
    lock = base.paired.try_lock(args.output / "coordinator.lock")
    if lock is None:
        raise RuntimeError("Campaign coordinator or worker is already active")
    with lock:
        save_immutable(args.output / "plan.json", plan)
        Campaign(args, cells, lock).run()


if __name__ == "__main__":

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    main()
