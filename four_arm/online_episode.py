"""Run one seeded scene using only this campaign's pre-episode experience."""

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
sys.path[:0] = [str(ROOT / "speedup"), str(ROOT)]
import run_fast  # noqa: E402
from qwen_terminal.run_native import native_manifest  # noqa: E402

SCOPES = {3: "task", 4: "action"}
LESSON_FIELDS = {"action_class", "assessment", "lesson", "next_check"}


def scene_reference(runtime):
    """Supply the frozen launcher with scene identities and an authenticated runtime."""
    raw = json.dumps(runtime, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(raw).hexdigest() != (HERE / "reference_protocol.sha256").read_text().strip():
        raise ValueError("The simulation and evaluation dependencies differ from the reference protocol")
    cases = {}
    for scene in json.loads((HERE / "scenes.json").read_bytes())["scenes"]:
        key = f"{scene['suite']}_{scene['task']}_{scene['seed']}"
        if key in cases:
            raise ValueError(f"Duplicate scene {key}")
        cases[key] = {"rgb": scene["rgb"]}
    return {"protocol": runtime, "cases": cases}


def campaign_snapshot(args, staging, scene):
    if scene is None:
        raise ValueError("The scene is absent from the paired evaluation manifest")
    if args.arm not in SCOPES:
        if args.bank is not None:
            raise ValueError("Arms 1 and 2 accept no RSI memory")
        return {}, None

    if args.bank is None:
        raise ValueError("The online RSI arm requires its explicit campaign snapshot")
    campaign = Path(os.environ["FOUR_ARM_ONLINE_ROOT"]).resolve(strict=True)
    path = args.bank.resolve(strict=True)
    receipt = json.loads((args.output.resolve().parent / "input.json").read_bytes())
    wave = receipt["wave"]
    if type(wave) is not int or wave < 1:
        raise ValueError("Invalid campaign wave")
    expected = campaign / "memory" / f"arm-{args.arm}" / f"wave-{wave:03d}.json"
    cell = f"{args.suite}_{args.task}_{args.seed}/arm-{args.arm}"
    if (
        path != expected
        or receipt["campaign"] != str(campaign)
        or receipt["cell"] != cell
        or receipt["bank"] != str(path)
    ):
        raise ValueError("Memory path does not match this campaign, arm, wave and attempt")
    raw = path.read_bytes()
    if receipt["snapshot_sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("Memory snapshot bytes differ from the dispatch receipt")
    bank = json.loads(raw)
    scope = SCOPES[args.arm]
    other = "action" if scope == "task" else "task"
    if (
        set(bank) != {"task", "action"}
        or bank[other] != []
        or not isinstance(bank[scope], list)
        or (wave == 1 and bank[scope])
    ):
        raise ValueError("The snapshot must contain only this arm's prior lessons")
    for lesson in bank[scope]:
        if (
            not isinstance(lesson, dict)
            or set(lesson) != LESSON_FIELDS
            or not all(isinstance(value, str) and value.strip() for value in lesson.values())
        ):
            raise ValueError("Invalid campaign lesson")
    data = "\n".join(
        json.dumps(item, ensure_ascii=False, separators=(",", ":")) for item in bank[scope]
    ).encode()
    snapshot = staging / "rsi_memory.txt"
    snapshot.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    return {"RSI_MEMORY_SNAPSHOT": str(snapshot), "RSI_MEMORY_SHA256": digest}, digest


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--arm", type=int, choices=(1, 2, 3, 4), required=True)
    parser.add_argument("--against")
    if not any(flag in sys.argv for flag in ("-h", "--help")):
        args, _ = parser.parse_known_args()
        if args.against:
            parser.error("The online study has its own independent memory history")

    base = run_fast.baseline
    source = base.runtimes
    run_once = base.run_once
    read = base.read
    runtime = base.paired.protocol_identity()
    reference = scene_reference(runtime)
    files = [
        HERE / "online_episode.py",
        HERE / "episode.py",
        HERE / "scenes.json",
        HERE / "reference_protocol.sha256",
        ROOT / "Harness VLA/rsi_eval/reflection.py",
        ROOT / "Harness VLA/rsi_eval/memory.py",
    ]

    def read_campaign(path):
        # The frozen launcher requests its reference catalog through read(). It
        # receives only the current software and the paired scene RGB checksums.
        if path == base.HISTORICAL / "plan.json":
            return reference
        return read(path)

    def runtimes(repro, settings):
        manifest = {str(p.relative_to(ROOT)): base.file_sha(p) for p in files}
        return {
            **source(repro, settings),
            "online_rsi": {"protocol": "empty-arm-local-wave-v1", "sha256": manifest},
            "native_stop": native_manifest(),
        }

    def launch(*args, **kwargs):
        # Keep the frozen protocol inventory, change only its child entry point.
        with patch.object(base, "HERE", HERE):
            return run_once(*args, **kwargs)

    with (
        patch.dict(os.environ),
        patch.object(base.paired, "protocol_identity", return_value=runtime),
        patch.object(base, "read", read_campaign),
        patch.object(base, "runtimes", runtimes),
        patch.object(base, "snapshot", campaign_snapshot),
        patch.object(base, "run_once", launch),
    ):
        for name in ("RSI_MEMORY_SNAPSHOT", "RSI_MEMORY_SHA256", "FUSION_BANK", "FUSION_AUDIT_LOG"):
            os.environ.pop(name, None)
        run_fast.main()


if __name__ == "__main__":

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, stop)
    main()
