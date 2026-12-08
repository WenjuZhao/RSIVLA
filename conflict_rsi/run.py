"""Schedule independent 3-2 and 4-2 learners on the frozen paired scene manifest."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "four_arm")]
from four_arm import run_online as online  # noqa: E402
from conflict_rsi import memory  # noqa: E402
from conflict_rsi.compare import ARMS, paired_report  # noqa: E402

base = online.base
BASELINE = ROOT / "four_arm/results/online_20261128/results.json"
METHOD = "online_conflict_resolved_rsi_v1"


def plan_for(args):
    plan = online.plan_for(args)
    for name in ("run.py", "compare.py", "worker.py", "memory.py", "resolver.py"):
        path = HERE / name
        plan["source_sha256"][str(path.relative_to(ROOT))] = base.sha256(path)
    plan.update(
        method=METHOD,
        arms=list(ARMS),
        variants={str(k): v for k, v in ARMS.items()},
        baseline_results_sha256=base.sha256(BASELINE),
        scenes=200,
        planned=400,
    )
    return plan


class Campaign(online.Campaign):
    def __init__(self, args, cells, controller):
        self.baseline_results = base.read(BASELINE)
        self.reported_count = -1
        # The frozen coordinator constructs its two arm-local banks through this class.
        with patch.object(online, "WaveMemory", memory.WaveMemory):
            super().__init__(args, cells, controller)

    def launch(self, cell, gpu):
        with (
            patch.object(online, "ENTRY", HERE / "worker.py"),
            patch.dict(os.environ, {"CONFLICT_RSI_ROOT": str(self.args.output)}),
        ):
            super().launch(cell, gpu)

    def dispatch(self):
        # A failed device query cannot establish availability. Keep other GPUs
        # eligible and retry this device on the next scheduler pass.
        self.gpu_query_errors = {}
        available = base.paired.gpu_available

        def idle(gpu, method):
            try:
                return available(gpu, method)
            except (
                OSError,
                subprocess.SubprocessError,
                ValueError,
                RuntimeError,
            ) as error:
                self.gpu_query_errors[gpu] = str(error)
                return False

        with patch.object(base.paired, "gpu_available", idle):
            super().dispatch()

    def publish(self, status, detail=""):
        if len(self.results) != self.reported_count:
            base.paired.write_json(self.args.output / "results.json", self.results)
            base.paired.write_json(
                self.args.output / "comparison.json",
                paired_report(self.results, self.baseline_results),
            )
            self.reported_count = len(self.results)
        by_variant = {}
        for arm, variant in ARMS.items():
            state = self.memory[arm]
            counts = Counter(
                r["verdict"]
                for k, r in self.results.items()
                if k.endswith(f"/arm-{arm}")
            )
            by_variant[variant] = {
                "assessed": sum(counts.values()),
                **{v: counts[v] for v in ("success", "failure", "inconclusive")},
                "committed_waves": state.wave,
                "raw_lessons": len(state.raw_lessons),
                "active_lessons": len(state.lessons),
            }
        waiting = status == "running" and not self.active and not detail
        base.paired.write_json(
            self.args.output / "progress.json",
            {
                "status": "queued" if waiting else status,
                "detail": "Waiting for an eligible GPU and scene lock."
                if waiting
                else detail,
                "planned": len(self.cells),
                "assessed": len(self.results),
                "by_variant": by_variant,
                "updated_at": base.paired.utc_now(),
                "eligible_gpus": self.args.gpus,
                "gpu_query_errors": getattr(self, "gpu_query_errors", {}),
                "active": {
                    str(g): {
                        "variant": ARMS[j.cell.arm],
                        "scene": j.cell.scene,
                        "pid": j.process.pid,
                        "attempt": str(j.attempt),
                    }
                    for g, j in self.active.items()
                },
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--gpus", nargs="+", type=int, default=list(range(8)))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    args.output, args.archives = args.output.resolve(), args.archives.resolve()
    args.master_seed, args.repeats, args.max_attempts, args.reserve_gib = (
        20261128,
        1,
        2,
        4,
    )
    if len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0:
        parser.error("Use distinct, nonnegative GPU IDs")
    if args.output.is_relative_to(args.archives) or args.archives.is_relative_to(
        args.output
    ):
        parser.error("Output and archive must be separate directories")
    cells = [c for c in online.load_cells() if c.arm in ARMS]
    plan = plan_for(args)
    if args.plan_only:
        print(json.dumps(plan, indent=2))
        return
    if args.resume:
        if plan != base.read(args.output / "plan.json") or not args.archives.is_dir():
            parser.error(
                "Resume requires the original campaign inputs, sources and archives"
            )
    else:
        if args.output.exists() or args.archives.exists():
            parser.error(
                "A new campaign requires unused output and archive directories"
            )
        args.output.mkdir(mode=0o700, parents=True)
        args.archives.mkdir(mode=0o700, parents=True)
    lock = base.paired.try_lock(args.output / "coordinator.lock")
    if lock is None:
        raise RuntimeError("A coordinator or worker already owns this campaign")
    with lock:
        online.save_immutable(args.output / "plan.json", plan)
        Campaign(args, cells, lock).run()


if __name__ == "__main__":

    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)
    main()
