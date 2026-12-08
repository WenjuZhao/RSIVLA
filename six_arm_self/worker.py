"""Launch a seeded fusion episode with this campaign's two pre-wave memory banks."""

from contextlib import ExitStack
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from four_arm import online_episode as shared  # noqa: E402
from qwen_terminal.run_native import native_manifest  # noqa: E402


def campaign_snapshot(args, staging, scene):
    if args.arm != 6 or scene is None or args.bank is None:
        raise ValueError("Fusion requires a paired scene and an explicit campaign snapshot")
    campaign = Path(os.environ["SIX_ARM_SELF_ROOT"]).resolve(strict=True)
    bank = args.bank.resolve(strict=True)
    receipt = json.loads((args.output.resolve().parent / "input.json").read_bytes())
    wave = receipt["wave"]
    cell = f"{args.suite}_{args.task}_{args.seed}/arm-6"
    if type(wave) is not int or not 1 <= wave <= 100:
        raise ValueError("Invalid fusion wave")
    scenes = json.loads((ROOT / "four_arm/scenes.json").read_bytes())["scenes"]
    wave_scenes = scenes[2 * (wave - 1) : 2 * wave]
    if not any((s["suite"], s["task"], s["seed"]) == (args.suite, args.task, args.seed) for s in wave_scenes):
        raise ValueError("This scene does not belong to the assigned wave")
    if (
        bank != campaign / "memory" / "arm-6" / f"wave-{wave:03d}.json"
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
    from six_arm_self.evidence import episode_evidence
    from preflight_cache import cached_checkpoint_digests
    from verify import adapter_manifest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", type=int, choices=[6], required=True)
    parser.add_argument("--suite", required=True)
    for name in ("task", "seed", "gpu", "master-seed"):
        parser.add_argument("--" + name, type=int, required=True)
    parser.add_argument("--repeats", type=int, choices=[1], required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.timeout = 1200
    base = shared.run_fast.baseline
    reference = base.paired.protocol_identity()
    scene = shared.scene_reference(reference)["cases"][f"{args.suite}_{args.task}_{args.seed}"]
    campaign = Path(os.environ["SIX_ARM_SELF_ROOT"]).resolve(strict=True)
    plan = base.read(campaign / "plan.json")
    if plan["method"] != "scheme6_placement_recovery_v1" or plan["master_seed"] != args.master_seed:
        raise ValueError("Unrelated arm-six campaign")
    if any(base.file_sha(ROOT / name) != digest for name, digest in plan["source_sha256"].items()):
        raise ValueError("Campaign code differs from the scheduled plan")
    staging = Path("/tmp") / f"rsivla-repro-{os.getuid()}" / f"{args.suite}_{args.task}_{args.seed}"
    from four_arm.run_batch import GPU_LOCKS

    staging.mkdir(parents=True, exist_ok=True, mode=0o700)
    GPU_LOCKS.mkdir(parents=True, exist_ok=True, mode=0o700)
    with ExitStack() as stack:
        locks = (
            base.locked(stack, staging / "scene.lock"),
            base.locked(stack, GPU_LOCKS / f"gpu-{args.gpu}.lock"),
        )
        if not base.paired.gpu_available(args.gpu, "qwen"):
            raise RuntimeError(f"GPU {args.gpu} is already occupied")
        if (staging / "episode").exists():
            raise RuntimeError(f"Unarchived episode in {staging}")
        env, bank_hash = campaign_snapshot(args, staging, scene)
        env.update(
            RSIVLA_REAL_VLA_PYTHON=os.environ.get("VLA_PYTHON")
            or "/home/wjzh/project/VLA_Tra/.venvs/hime-pi05/bin/python",
            VLA_PYTHON=str(ROOT / "speedup/vla-python.sh"),
        )
        args.output.mkdir()
        protocol = dict(
            version="seeded-rollout-v1",
            arm=6,
            suite=args.suite,
            task=args.task,
            scene_seed=args.seed,
            master_seed=args.master_seed,
            gpu=base.gpu_info(args.gpu),
            watchdog_s=args.timeout,
            timeout_scoring="inconclusive",
            historical_initial_rgb=scene["rgb"],
            memory_sha256=bank_hash,
            working_directory=str(staging / "episode"),
            reference=reference,
            code=plan["source_sha256"],
            weights_sha256=cached_checkpoint_digests(reference),
            runtimes={
                **base.runtimes(base.REPRO, reference["runtime_settings"]),
                "performance_adapter": adapter_manifest(True),
                "native_stop": native_manifest(),
            },
        )
        base.save(args.output / "protocol.json", protocol)
        shutil.copyfile(env["FUSION_BANK"], args.output / f"{bank_hash}.json")
        status = dict(status="running", verified=False, completed=0, planned=1)
        base.save(args.output / "status.json", status)
        try:
            archive = args.output / "run-1"
            with patch.object(base, "HERE", HERE):
                base.run_once(args, staging, archive, 1, protocol, env, locks)
            episode_evidence(archive)
            status.update(status="complete", completed=1)
        except BaseException as exc:
            status.update(status="unverified", reason=str(exc))
            raise
        finally:
            base.save(args.output / "status.json", status)


if __name__ == "__main__":

    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, stop)
    main()
