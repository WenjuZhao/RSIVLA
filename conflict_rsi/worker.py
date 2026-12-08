"""Run one conflict-resolved RSI cell with the original arm's native planner and seeds."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from four_arm import online_episode as native  # noqa: E402

METHOD = "online_conflict_resolved_rsi_v1"


def provenance(args, campaign):
    """Validate the campaign, assigned attempt and pre-wave bank before admitting the worker."""
    plan_file = campaign / "plan.json"
    plan_raw = plan_file.read_bytes()
    plan = json.loads(plan_raw)
    if (
        plan["method"] != METHOD
        or plan["arms"] != [3, 4]
        or args.master_seed != plan["master_seed"]
        or plan["repeats_per_cell"] != args.repeats
        or plan["watchdog_s"] != args.timeout
    ):
        raise ValueError(
            "Worker arguments do not match this conflict-resolved campaign"
        )

    inventory = plan["source_sha256"]
    for name in ("worker.py", "resolver.py", "memory.py", "run.py"):
        if f"conflict_rsi/{name}" not in inventory:
            raise ValueError(
                f"Missing conflict-resolved source {name} in campaign plan"
            )
    for path, expected in inventory.items():
        if native.run_fast.baseline.file_sha(ROOT / path) != expected:
            raise ValueError(f"Campaign source changed after dispatch: {path}")

    output = args.output.resolve()
    attempt = output.parent
    receipt = json.loads((attempt / "input.json").read_bytes())
    scene = f"{args.suite}_{args.task}_{args.seed}"
    cell = f"{scene}/arm-{args.arm}"
    wave = receipt["wave"]
    if (
        type(wave) is not int
        or not 1 <= wave <= plan["waves"]
        or output.name != "cell"
        or not re.fullmatch(r"attempt-\d{4,}", attempt.name)
        or attempt.parent != Path(plan["archive"]).resolve(strict=True) / cell
        or receipt["cell"] != cell
        or receipt["campaign"] != str(campaign)
    ):
        raise ValueError(
            "Unexpected campaign, wave or output location for this attempt"
        )
    scenes = json.loads((ROOT / "four_arm/scenes.json").read_bytes())["scenes"]
    wave_scenes = scenes[(wave - 1) * 2 : wave * 2]
    if not any(
        (row["suite"], row["task"], row["seed"]) == (args.suite, args.task, args.seed)
        for row in wave_scenes
    ):
        raise ValueError("Scenario does not belong to the dispatched wave")

    bank = args.bank.resolve(strict=True)
    if (
        bank != campaign / "memory" / f"arm-{args.arm}" / f"wave-{wave:03d}.json"
        or str(bank) != receipt["bank"]
        or native.run_fast.baseline.file_sha(bank) != receipt["snapshot_sha256"]
    ):
        raise ValueError(
            "Resolved memory does not belong to this campaign, arm and wave"
        )
    return {
        "method": METHOD,
        "scheme": f"{args.arm}-2",
        "campaign": str(campaign),
        "plan_sha256": hashlib.sha256(plan_raw).hexdigest(),
        "wave": wave,
        "bank_sha256": receipt["snapshot_sha256"],
        "resolver_sha256": inventory["conflict_rsi/resolver.py"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, type=int, choices=(3, 4))
    parser.add_argument("--suite", required=True)
    for name in ("task", "seed", "gpu", "master-seed"):
        parser.add_argument("--" + name, type=int, required=True)
    parser.add_argument("--repeats", type=int, required=True, choices=[1])
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    campaign = Path(os.environ["CONFLICT_RSI_ROOT"]).resolve(strict=True)
    metadata = provenance(args, campaign)
    baseline = native.run_fast.baseline
    runtimes = baseline.runtimes

    def campaign_runtimes(repro, settings):
        return {**runtimes(repro, settings), "conflict_rsi": metadata}

    # Native launch authenticates the receipt and snapshot again under the scene
    # and GPU locks, then executes its original planning, reflection and scoring.
    with (
        patch.dict(os.environ, FOUR_ARM_ONLINE_ROOT=str(campaign)),
        patch.object(baseline, "runtimes", campaign_runtimes),
    ):
        native.main()


if __name__ == "__main__":

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, stop)
    main()
