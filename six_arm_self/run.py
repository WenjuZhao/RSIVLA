"""Queue and run scheme six with its own cold-start, two-scope retrospective memory."""

import argparse
import hashlib
from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "four_arm")]
from four_arm import run_online as online  # noqa: E402
from six_arm_self.memory import SCOPES, WaveMemory, save_immutable  # noqa: E402

base = online.base
ENTRY = HERE / "worker.py"
PREDECESSOR = ROOT / "four_arm/results/online_20261128"


def load_cells():
    # load_cells validates the shared scene-only manifest. The four source cells
    # have identical initial scene data; only their arm labels differ.
    return [replace(cell, arm=6) for cell in online.load_cells() if cell.arm == 1]


def verify_gate_bank(archive, bank):
    """Match both fusion inputs observed by the planner to this wave's published memory."""
    snapshot = base.read(bank)
    fields = ("action_class", "assessment", "lesson", "next_check")
    gate = archive / "run-1/episode/gate_events.jsonl"
    with gate.open() as events:
        first = json.loads(next(events, "null"))
    if not isinstance(first, dict) or first.get("event") != "init":
        raise ValueError(f"Missing scheme-six planner initialization: {gate}")
    for scope in SCOPES:
        text = "\n".join(
            json.dumps({key: e[key] for key in fields}, ensure_ascii=False, separators=(",", ":"))
            for e in snapshot[scope]
        )
        if first.get(f"{scope}_sha256") != hashlib.sha256(text.encode()).hexdigest():
            raise ValueError(f"Planner loaded a different {scope} bank: {archive}")


def predecessor_complete(path, plan_sha256):
    if base.sha256(path / "plan.json") != plan_sha256:
        raise ValueError("The queued predecessor plan changed")
    progress_file = path / "progress.json"
    if not progress_file.is_file():
        return False
    progress = base.read(progress_file)
    return (
        progress.get("status") == "complete"
        and progress.get("planned") == 800
        and progress.get("assessed") == 800
        and progress.get("active") == {}
        and base.available_lock(path / "coordinator.lock")
    )


def plan_for(args):
    upstream_file = args.after / "plan.json"
    upstream = base.read(upstream_file)
    if (
        upstream.get("method"),
        upstream.get("arms"),
        upstream.get("waves"),
        upstream.get("scenes_per_wave"),
    ) != ("online_rsi_from_empty_v1", [1, 2, 3, 4], 100, 2):
        raise ValueError("Expected the four-arm online campaign as GPU predecessor")

    inventory = online.plan_for(args)["source_sha256"].copy()
    for path in (
        Path(__file__),
        HERE / "memory.py",
        ENTRY,
        HERE / "episode.py",
        HERE / "planner.py",
        HERE / "review.py",
        HERE / "evidence.py",
        ROOT / "five_arm_self/planner.py",
        ROOT / "five_arm_self/review.py",
        ROOT / "scheme5/planner.py",
    ):
        inventory[str(path.relative_to(ROOT))] = base.sha256(path)
    return {
        "method": "scheme6_placement_recovery_v1",
        "arms": [6],
        "scenes": 200,
        "waves": 100,
        "scenes_per_wave": 2,
        "master_seed": args.master_seed,
        "repeats_per_cell": 1,
        "watchdog_s": 1200,
        "max_attempts": args.max_attempts,
        "initial_memory": {"task": [], "action": []},
        "archive": str(args.archives),
        "source_sha256": inventory,
        "gpu_schedule": "shared_idle" if args.share_gpus else "after_predecessor",
        "four_arm_campaign": str(args.after),
        "gpu_predecessor": None if args.share_gpus else str(args.after),
        "predecessor_plan_sha256": base.sha256(upstream_file),
    }


class Campaign(online.Campaign):
    """Use the frozen GPU/scene admission and scoring logic with one independent learning stream."""

    def __init__(self, args, cells, controller):
        self.args, self.cells, self.controller = args, cells, controller
        self.active = {}
        self.results = {}
        self.failures = Counter()
        self.memory = WaveMemory(args.output / "memory/arm-6", cells)
        self.started = base.paired.utc_now()
        if args.resume:
            for cell in cells:
                for attempt in sorted((args.archives / cell.key).glob("attempt-*")):
                    self.record(cell, attempt)
        self.advance()

    def advance(self):
        self.memory.advance(self.results)
        self.memory.audit_frontier(self.results)

    def candidates(self):
        return [cell for cell in self.memory.current if cell.key not in self.results]

    def launch(self, cell, gpu):
        folder = self.args.archives / cell.key
        prior = sorted(folder.glob("attempt-*"))
        number = int(prior[-1].name.split("-")[1]) + 1 if prior else 1
        attempt = folder / f"attempt-{number:04d}"
        attempt.mkdir(parents=True)
        bank = self.memory.bank
        wave = self.memory.wave + 1
        save_immutable(
            attempt / "input.json",
            {
                "campaign": str(self.args.output),
                "cell": cell.key,
                "wave": wave,
                "bank": str(bank),
                "snapshot_sha256": base.sha256(bank),
            },
        )
        command = [
            str(base.PLANNER),
            "-u",
            "-B",
            str(ENTRY),
            "--arm",
            "6",
            "--suite",
            cell.suite,
            "--task",
            str(cell.task),
            "--seed",
            str(cell.seed),
            "--gpu",
            str(gpu),
            "--master-seed",
            str(self.args.master_seed),
            "--repeats",
            "1",
            "--bank",
            str(bank),
            "--output",
            str(attempt / "cell"),
        ]
        with (attempt / "launch.log").open("x") as log:
            proc = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(self.controller.fileno(),),
                env={**os.environ, "SIX_ARM_SELF_ROOT": str(self.args.output)},
            )
        self.active[gpu] = base.Job(cell, proc, attempt)
        print(
            base.paired.utc_now(), "started", cell.key, f"wave {wave}, GPU {gpu}, PID {proc.pid}", flush=True
        )

    def record(self, cell, attempt):
        if not (attempt / "launch.log").exists():
            return
        receipt = base.read(attempt / "input.json")
        wave = self.cells.index(cell) // 2 + 1
        bank = self.memory.root / f"wave-{wave:03d}.json"
        if receipt != {
            "campaign": str(self.args.output),
            "cell": cell.key,
            "wave": wave,
            "bank": str(bank),
            "snapshot_sha256": base.sha256(bank),
        }:
            raise ValueError(f"Unexpected scheme-six attempt input: {attempt}")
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
        elif result.get("run_id"):
            archive = Path(result["archive"])
            sha = receipt["snapshot_sha256"]
            if (
                base.read(archive / "protocol.json")["memory_sha256"] != sha
                or base.sha256(archive / f"{sha}.json") != sha
            ):
                raise ValueError(f"Scheme-six planner bank differs from the dispatch receipt: {archive}")
            if result["verdict"] in ("success", "failure"):
                verify_gate_bank(archive, bank)
        if cell.key in self.results:
            raise ValueError(f"Duplicate scheme-six outcome: {cell.key}")
        self.results[cell.key] = {**result, "wave": wave, "snapshot_sha256": receipt["snapshot_sha256"]}

    def publish(self, status, detail=""):
        counts = Counter(v["verdict"] for v in self.results.values())
        progress = {
            "status": status,
            "detail": detail,
            "planned": len(self.cells),
            "assessed": len(self.results),
            "scored": counts["success"] + counts["failure"],
            "by_arm": {"6": {v: counts[v] for v in ("success", "failure", "inconclusive")}},
            "memory": {scope: len(self.memory.lessons[scope]) for scope in SCOPES},
            "committed_waves": self.memory.wave,
            "session_started_at": self.started,
            "updated_at": base.paired.utc_now(),
            "archive": str(self.args.archives),
            "gpu_schedule": "shared_idle" if self.args.share_gpus else "after_predecessor",
            "gpu_predecessor": None if self.args.share_gpus else str(self.args.after),
            "active": {
                str(g): {"cell": j.cell.key, "pid": j.process.pid, "attempt": str(j.attempt)}
                for g, j in self.active.items()
            },
        }
        base.paired.write_json(self.args.output / "results.json", self.results)
        base.paired.write_json(self.args.output / "progress.json", progress)

    def wait_then_run(self, plan):
        try:
            if plan["gpu_schedule"] == "after_predecessor":
                while not predecessor_complete(self.args.after, plan["predecessor_plan_sha256"]):
                    self.publish(
                        "queued",
                        "Waiting for the four-arm campaign to finalize 800 trials and release its lock.",
                    )
                    time.sleep(60)
            if plan_for(self.args) != plan:
                raise ValueError("Evaluation code or inputs changed while this campaign was queued.")
        except BaseException as exc:
            self.publish("paused", f"{type(exc).__name__}: {exc}")
            raise
        super().run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--after", type=Path, default=PREDECESSOR, help="Four-arm campaign sharing the GPUs")
    parser.add_argument(
        "--share-gpus",
        action="store_true",
        default=None,
        help="Use idle GPUs alongside the four-arm campaign as soon as they are available",
    )
    parser.add_argument("--gpus", type=int, nargs="+", default=[4, 5, 6, 7])
    parser.add_argument("--master-seed", type=int, default=20261128)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--reserve-gib", type=float, default=4)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.output, args.archives, args.after = (p.resolve() for p in (args.output, args.archives, args.after))
    args.repeats = 1
    if (
        len(args.gpus) != len(set(args.gpus))
        or min(args.gpus) < 0
        or not 0 <= args.master_seed < 2**32
        or args.max_attempts < 1
        or not args.reserve_gib > 0
        or any(
            p.is_relative_to(q)
            for p in (args.output, args.archives, args.after)
            for q in (args.output, args.archives, args.after)
            if p != q
        )
        or len({args.output, args.archives, args.after}) != 3
    ):
        parser.error("Use separate campaign and archive paths and valid device and budget settings")
    saved_plan = base.read(args.output / "plan.json") if args.resume else None
    if args.share_gpus is None:
        args.share_gpus = bool(saved_plan and saved_plan.get("gpu_schedule") == "shared_idle")
    cells, plan = load_cells(), plan_for(args)
    if args.plan_only:
        print(json.dumps(plan, indent=2))
        return
    if args.resume:
        if plan != saved_plan or not args.archives.is_dir():
            parser.error("Inputs or code differ from the saved scheme-six campaign")
    else:
        if args.output.exists() or args.archives.exists():
            parser.error("Fresh runs require unused campaign and archive directories")
        args.output.mkdir(mode=0o700, parents=True)
        args.archives.mkdir(mode=0o700, parents=True)
    lock = base.paired.try_lock(args.output / "coordinator.lock")
    if lock is None:
        raise RuntimeError("This scheme-six campaign is already running or queued")
    with lock:
        save_immutable(args.output / "plan.json", plan)
        Campaign(args, cells, lock).wait_then_run(plan)


if __name__ == "__main__":

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    main()
