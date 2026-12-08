"""Verify and index the original four-arm, 200-scene study without changing its data."""

import argparse
import csv
import filecmp
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from PIL import Image


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
RESULTS = PROJECT / "scheme5/results"
RUNS = Path("/disk1/wjzh/LLMDM/runs/harness-vla")
BATCHES = (
    RUNS / "rsi_object_40pairs_20261123_run01",
    RUNS / "object_extension_20pairs_seed5_20261124_run01",
    RUNS / "object_extension_20pairs_seed6_20261124_run01",
    RUNS / "object_extension_20pairs_seed7_20261125_run01",
    PROJECT / "object_lan_object_seeds3-7",
)
ARMS = ("pi05", "qwen", "task", "action")
SCORE_COLUMNS = ("arm1_pi05", "arm2_qwen_harness", "arm3_task_rsi", "arm4_action_rsi")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_episode(case, arm, metadata, bank, index_path):
    attempt = Path(metadata["attempt"])
    episode = attempt / "episode"
    score_bytes = (episode / "summary.json").read_bytes()
    states_bytes = (episode / "states.json").read_bytes()
    score = json.loads(score_bytes)
    steps = json.loads(states_bytes)["steps"]
    native = score["native"]
    final = next((step for step in steps if step["terminated"] or step["truncated"]), steps[-1])
    verdict = score["verdict"]
    require(
        verdict in ("success", "failure")
        and verdict == case["reference"][arm] == metadata["verdict"]
        and (verdict == "success") == final["terminated"],
        f"Verdict disagrees at {episode}",
    )
    require(
        all(final[k] == native[k] for k in ("step_idx", "terminated", "truncated"))
        and steps[0]["extras"]["task_language"] == native["task_language"] == case["goal"],
        f"Native terminal state or instruction disagrees at {episode}",
    )
    with Image.open(episode / "agentview_policy.png/00.png") as initial:
        rgb_hash = digest(initial.convert("RGB").tobytes())
    require(
        rgb_hash == metadata["initial_rgb_sha256"] == case["rgb"] == score["initial_rgb_sha256"],
        f"Initial observation disagrees at {episode}",
    )
    source = {
        "suite": case["suite"],
        "task_id": case["task"],
        "scene_seed": case["seed"],
        "arm": ARMS.index(arm) + 1,
        "method": arm,
        "verdict": verdict,
        "source_progress": str(index_path),
        "source_episode": str(episode),
        "summary_sha256": digest(score_bytes),
        "states_sha256": digest(states_bytes),
        "initial_rgb_sha256": rgb_hash,
        "native": native,
    }
    if arm in ("task", "action"):
        snapshot = (attempt / "rsi_memory.txt").read_bytes()
        worker = json.loads((attempt / "rsi_worker.json").read_bytes())
        expected = "\n".join(
            json.dumps(lesson, ensure_ascii=False, separators=(",", ":")) for lesson in bank[arm]
        ).encode()
        require(
            snapshot == expected
            and digest(snapshot) == worker["memory_sha256"]
            and len(bank[arm]) == worker["prior_case_count"],
            f"Scene-start memory disagrees at {attempt}",
        )
        source.update(bank_sha256=Path(case["bank"]).stem, memory_sha256=digest(snapshot))
    return source


def create_archive(staging):
    plan_path = RESULTS / "plan.json"
    cases = json.loads(plan_path.read_bytes())["cases"]
    inputs = {"scheme5/results/plan.json": plan_path, "scheme5/results/paired.csv": RESULTS / "paired.csv"}
    scores = {}
    sources = []
    for batch in BATCHES:
        index_path = batch / "progress.json"
        inputs[f"source_indexes/{batch.name}/progress.json"] = index_path
        for row in json.loads(index_path.read_bytes())["pairs"]:
            scene = (row["suite"], row["task"], row["seed"])
            key = "_".join(map(str, scene))
            case = cases[key]
            require(
                row["status"] == "matched"
                and scene not in scores
                and set(row["arms"]) == set(ARMS)
                and scene == (case["suite"], case["task"], case["seed"]),
                f"Invalid pair for {key}",
            )
            bank_path = RESULTS / "banks" / case["bank"]
            bank_bytes = bank_path.read_bytes()
            require(bank_path.name == digest(bank_bytes) + ".json", f"Invalid bank hash for {key}")
            inputs[f"scheme5/results/banks/{bank_path.name}"] = bank_path
            bank = json.loads(bank_bytes)
            sources.extend(verify_episode(case, arm, row["arms"][arm], bank, index_path) for arm in ARMS)
            scores[scene] = [case["reference"][arm] for arm in ARMS]
    require(len(scores) == len(cases) == 200 and len(sources) == 800, "Incomplete original experiment")

    with (staging / "results.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["suite", "task_id", "scene_seed", *SCORE_COLUMNS])
        writer.writerows([*scene, *scores[scene]] for scene in sorted(scores))
    with (staging / "sources.jsonl").open("w", encoding="utf-8") as output:
        for source in sorted(sources, key=lambda s: (s["suite"], s["task_id"], s["scene_seed"], s["arm"])):
            output.write(json.dumps(source, ensure_ascii=False) + "\n")

    inputs.update({name: staging / name for name in ("results.csv", "sources.jsonl")})
    with ZipFile(staging / "inputs.zip", "w") as archive:
        for name, path in sorted(inputs.items()):
            # Stable timestamps allow byte-for-byte verification on subsequent runs.
            archive.writestr(
                ZipInfo(name, (1980, 1, 1, 0, 0, 0)), path.read_bytes(), compress_type=ZIP_DEFLATED
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "historical")
    output = parser.parse_args().output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as workspace:
        staging = Path(workspace) / "historical"
        staging.mkdir()
        create_archive(staging)
        if output.exists():
            for path in staging.iterdir():
                require(
                    filecmp.cmp(path, output / path.name, shallow=False),
                    f"File differs from existing historical archive: {output / path.name}",
                )
        else:
            staging.rename(output)
    print(f"Verified 800 original rollouts across 200 paired scenes and their RSI inputs: {output}")


if __name__ == "__main__":
    main()
