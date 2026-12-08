"""Launch a seeded fusion episode with this campaign's two pre-wave memory banks."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from four_arm import online_episode as shared  # noqa: E402
from qwen_terminal.run_native import native_manifest  # noqa: E402


def campaign_snapshot(args, staging, scene):
    if args.arm != 5 or scene is None or args.bank is None:
        raise ValueError("Fusion requires a paired scene and an explicit campaign snapshot")
    campaign = Path(os.environ["FIVE_ARM_SELF_ROOT"]).resolve(strict=True)
    bank = args.bank.resolve(strict=True)
    receipt = json.loads((args.output.resolve().parent / "input.json").read_bytes())
    wave = receipt["wave"]
    cell = f"{args.suite}_{args.task}_{args.seed}/arm-5"
    if type(wave) is not int or not 1 <= wave <= 100:
        raise ValueError("Invalid fusion wave")
    scenes = json.loads((ROOT / "four_arm/scenes.json").read_bytes())["scenes"]
    wave_scenes = scenes[2 * (wave - 1) : 2 * wave]
    if not any((s["suite"], s["task"], s["seed"]) == (args.suite, args.task, args.seed) for s in wave_scenes):
        raise ValueError("This scene does not belong to the assigned wave")
    if (
        bank != campaign / "memory" / "arm-5" / f"wave-{wave:03d}.json"
        or receipt["bank"] != str(bank)
        or receipt["campaign"] != str(campaign)
        or receipt["cell"] != cell
    ):
        raise ValueError("Fusion memory must come from this arm, campaign, wave and attempt")

    raw = bank.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != receipt["snapshot_sha256"]:
        raise ValueError("Memory differs from the dispatch receipt")
    banks = json.loads(raw)
    if set(banks) != {"task", "action"}:
        raise ValueError("Expected task and action banks")
    for lessons in banks.values():
        if not isinstance(lessons, list) or len(lessons) > 2 * (wave - 1):
            raise ValueError("The first wave must be empty; only earlier waves may contribute")
        for lesson in lessons:
            if (
                not isinstance(lesson, dict)
                or set(lesson) != shared.LESSON_FIELDS
                or not all(isinstance(v, str) and v.strip() for v in lesson.values())
            ):
                raise ValueError("Invalid fusion lesson")
    # The original fusion planner authenticates this content-addressed file by name.
    frozen = staging / f"{digest}.json"
    frozen.write_bytes(raw)
    return {
        "FUSION_BANK": str(frozen),
        "FUSION_AUDIT_LOG": str(staging / "episode/gate_events.jsonl"),
    }, digest


def main():
    check = argparse.ArgumentParser(add_help=False)
    check.add_argument("--arm", type=int, choices=(5,), required=True)
    check.add_argument("--against")
    if not any(flag in sys.argv for flag in ("-h", "--help")):
        args, _ = check.parse_known_args()
        if args.against:
            check.error("Historical memory replay has a different protocol")

    fast = shared.run_fast
    base = fast.baseline
    inventory, run_once, read_file = base.runtimes, base.run_once, base.read
    runtime = base.paired.protocol_identity()
    reference = shared.scene_reference(runtime)

    def read(path):
        if path == base.HISTORICAL / "plan.json":
            return reference
        return read_file(path)

    def runtimes(repro, settings):
        files = [
            HERE / "worker.py",
            HERE / "episode.py",
            HERE / "planner.py",
            HERE / "review.py",
            ROOT / "scheme5/planner.py",
            ROOT / "four_arm/episode.py",
            ROOT / "four_arm/online_episode.py",
            ROOT / "four_arm/scenes.json",
            ROOT / "four_arm/reference_protocol.sha256",
            ROOT / "Harness VLA/rsi_eval/reflection.py",
            ROOT / "Harness VLA/rsi_eval/memory.py",
        ]
        return {
            **inventory(repro, settings),
            "native_stop": native_manifest(),
            "fusion_online_rsi": {
                "protocol": "self-trained-task-action-v2",
                "sha256": {str(p.relative_to(ROOT)): base.file_sha(p) for p in files},
            },
        }

    def launch(*args, **kwargs):
        with patch.object(base, "HERE", HERE):
            return run_once(*args, **kwargs)

    with (
        patch.dict(os.environ),
        patch.object(base.paired, "protocol_identity", return_value=runtime),
        patch.object(base, "read", read),
        patch.object(base, "runtimes", runtimes),
        patch.object(base, "snapshot", campaign_snapshot),
        patch.object(base, "run_once", launch),
    ):
        for name in ("RSI_MEMORY_SNAPSHOT", "RSI_MEMORY_SHA256", "FUSION_BANK", "FUSION_AUDIT_LOG"):
            os.environ.pop(name, None)
        fast.main()


if __name__ == "__main__":

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, stop)
    main()
