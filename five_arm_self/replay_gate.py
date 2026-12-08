"""Replay both recovery gates on recorded arm-four tool returns using an always-matching test lesson."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from five_arm_self.planner import EvidenceGate  # noqa: E402
from scheme5.planner import EvidenceGate as PreviousGate  # noqa: E402
from scheme5.replay import RETURN, STEP  # noqa: E402

PROBE = [
    {
        "action_class": "episode",
        "assessment": "failure",
        "lesson": (
            "After repeated unsuccessful grasp, pick, release, placement, or movement, "
            "change strategy, reposition, and relocalize the target."
        ),
        "next_check": "Verify the object and destination in the current observation.",
    }
]


@dataclass
class Counts:
    total: int = 0
    replayed: int = 0
    previous_task_hints: int = 0
    revised_task_hints: int = 0
    first_placement_checks: int = 0
    unmatched_action_returns: int = 0


def replay_episode(episode, counts):
    states = json.loads((episode / "states.json").read_bytes())["steps"]
    steps = {s["step_idx"]: s for s in states if s.get("command")}
    end = min(
        (i for i, s in steps.items() if s.get("terminated") or s.get("truncated")),
        default=max(steps, default=0),
    )
    seen = set()
    previous = PreviousGate(PROBE)
    revised = EvidenceGate(PROBE)
    with (episode / "run.log").open(errors="replace") as log:
        for line in log:
            header = RETURN.match(line[:2000])
            if not header:
                continue
            name, payload = header.groups()
            match = STEP.match(payload)
            if not match:
                continue
            idx = int(match[1])
            if idx > end:
                break
            step = steps.get(idx)
            if idx in seen or step is None or name != step["command"]["action"]:
                continue
            seen.add(idx)
            args = {k: v for k, v in step["command"].items() if k != "action"}
            # A native state alone cannot justify intervention: the tool had to return to Qwen.
            result = {
                "step": idx,
                "state": step["state"],
                "terminated": step["terminated"],
                "truncated": step["truncated"],
                "log": {k: step[k] for k in ("command", "result", "elapsed_s")},
            }
            previous.observe(name, args, result)
            revised.observe(name, args, result)
            if idx == end:
                break

    counts.replayed += 1
    counts.previous_task_hints += previous.fired
    counts.revised_task_hints += revised.fired
    counts.first_placement_checks += revised.first_release_step is not None
    counts.unmatched_action_returns += sum(i <= end and i not in seen for i in steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=151, help="First N scenes in the paired study order")
    parser.add_argument(
        "--results", type=Path, default=ROOT / "four_arm/results/online_20261128/results.json"
    )
    args = parser.parse_args()
    scenes = json.loads((ROOT / "four_arm/scenes.json").read_bytes())["scenes"]
    if not 1 <= args.count <= len(scenes):
        parser.error(f"--count must be between 1 and {len(scenes)}")
    results = json.loads(args.results.read_bytes())
    names = {
        (True, True): "both_succeeded",
        (True, False): "only_arm3_succeeded",
        (False, True): "only_arm4_succeeded",
        (False, False): "neither_succeeded",
    }
    groups = {name: Counts() for name in names.values()}
    pending = []
    missing = []
    for scene in scenes[: args.count]:
        key = f"{scene['suite']}_{scene['task']}_{scene['seed']}"
        arm3, arm4 = results.get(f"{key}/arm-3"), results.get(f"{key}/arm-4")
        if arm3 is None or arm4 is None:
            pending.append(key)
            continue
        group = names[arm3["verdict"] == "success", arm4["verdict"] == "success"]
        counts = groups[group]
        counts.total += 1
        episode = Path(arm4["archive"]) / "run-1/episode"
        if not all((episode / f).is_file() for f in ("states.json", "run.log")):
            missing.append(key)
            continue
        replay_episode(episode, counts)

    print(
        json.dumps(
            {
                "scenes_requested": args.count,
                "probe": "Always-matching synthetic task lesson; counts describe triggers, not success rates.",
                "groups": {name: asdict(counts) for name, counts in groups.items()},
                "unpaired": pending,
                "missing_arm4_trace": missing,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
