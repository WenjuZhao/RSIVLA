"""Compare the completed task-RSI and action-RSI trials on the same 200 scenes."""

import csv
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis"
VISUAL = {"read_image", "view_env_state", "segment", "back_project", "view_camera_meta", "surface_normal_at"}
VLA = {"pi0_pick", "pi0_doubled"}
TOOL = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d).*?\[api_loop\] \[tool>\] (\w+)\(")


def read(file):
    return json.loads(file.read_bytes())


def trace(result):
    ep = Path(result["archive"]) / "run-1/episode"
    row = {"archive": str(ep), "verdict": result["verdict"], "reason": result.get("reason", "")}
    if not (ep / "states.json").is_file() or not (ep / "summary.json").is_file():
        return row, [], []
    summary = read(ep / "summary.json")
    actions = [s for s in read(ep / "states.json")["steps"] if s.get("command")]
    names = [s["command"]["action"] for s in actions]
    picks = [s for s in actions if s["command"]["action"] == "pi0_pick"]
    picked = next((s["step_idx"] for s in picks if s["result"].get("success") is True), 0)
    # Explicit release/open command after a positive pickup report. Neither proves object placement.
    opens = [
        s["step_idx"]
        for s in actions
        if picked
        and s["step_idx"] > picked
        and (
            s["command"]["action"] == "release"
            or (s["command"]["action"] == "set_gripper" and s["command"].get("gripper", 0) < 0)
        )
    ]
    later_picks = sum(s["step_idx"] > opens[0] for s in picks) if opens else 0
    calls = []
    elapsed = summary.get("planner", {}).get("elapsed_s")
    end = None
    with (ep / "run.log").open(errors="replace") as log:
        for line in log:
            match = TOOL.match(line[:300])
            if match:
                calls.append((datetime.fromisoformat(match[1]).timestamp(), match[2]))
            if " [agent] elapsed: " in line[:100]:
                end = datetime.fromisoformat(line[:19]).timestamp()
    timed_calls = [(t - end + elapsed, n) for t, n in calls] if elapsed and end else []
    row.update(
        seconds=elapsed,
        steps=len(names),
        visual_calls=sum(n in VISUAL for _, n in calls),
        vla_calls=sum(n in VLA for _, n in calls),
        all_tools=len(calls),
        first_pick_ok=picked,
        first_explicit_open_after_pick=opens[0] if opens else 0,
        subsequent_picks=later_picks,
        last_action=names[-1] if names else "",
        native_terminal_tool=next((s["command"]["action"] for s in actions if s.get("terminated")), ""),
        physical_sequence=" ".join(names),
    )
    return row, actions, timed_calls


def prefix(a, b):
    return next((n for n, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def rank_correlation(x, y):
    def ranks(v):
        lookup = {}
        for i, n in enumerate(sorted(v)):
            lookup.setdefault(n, []).append(i)
        return [sum(lookup[n]) / len(lookup[n]) for n in v]

    a, b = ranks(x), ranks(y)
    mid = (len(a) - 1) / 2
    return (
        sum((i - mid) * (j - mid) for i, j in zip(a, b))
        / (sum((i - mid) ** 2 for i in a) * sum((j - mid) ** 2 for j in b)) ** 0.5
    )


def compare():
    results = read(ROOT / "results/online_20261128/results.json")
    scenes = read(ROOT / "scenes.json")["scenes"]
    rows = []
    for scene in scenes:
        k = f"{scene['suite']}_{scene['task']}_{scene['seed']}"
        both = [trace(results[f"{k}/arm-{a}"]) for a in (3, 4)]
        a, b = (item[0] for item in both)
        group = {
            (True, True): "both",
            (True, False): "only3",
            (False, True): "only4",
            (False, False): "neither",
        }[a["verdict"] == "success", b["verdict"] == "success"]
        row = dict(scene=k, suite=scene["suite"], group=group)
        for arm, (data, _, _) in zip((3, 4), both):
            row.update({f"arm{arm}_{field}": value for field, value in data.items()})
        if (
            "steps" in a
            and "steps" in b
            and all(v["reason"] != "infrastructure_attempts_exhausted" for v in (a, b))
        ):
            cs = [[s["command"] for s in steps] for _, steps, _ in both]
            names = [[c["action"] for c in cmds] for cmds in cs]
            row["same_initial_tool_count"] = prefix(*names)
            row["same_initial_command_count"] = prefix(*cs)
            if group in ("only3", "only4"):
                lost = b if group == "only3" else a
                row["non_success_trace"] = (
                    "explicit_open_then_retry_pick"
                    if lost["subsequent_picks"]
                    else "explicit_open_no_retry_pick"
                    if lost["first_explicit_open_after_pick"]
                    else "positive_pick_no_explicit_open"
                    if lost["first_pick_ok"]
                    else "no_positive_pick_report"
                )
            # Compare decisions at equal elapsed time while both planners are still active.
            horizon = min(180, a["seconds"], b["seconds"])
            row["early_window_s"] = horizon
            for arm, (_, _, calls) in zip((3, 4), both):
                assert calls
                early = [n for t, n in calls if t < horizon]
                row[f"arm{arm}_early_visual"] = sum(n in VISUAL for n in early)
                row[f"arm{arm}_early_vla"] = sum(n in VLA for n in early)
        rows.append(row)
    return rows


if __name__ == "__main__":
    rows = compare()
    fields = dict.fromkeys(k for row in rows for k in row)
    with (OUT / "paired_traces_200.csv").open("w", newline="") as handle:
        out = csv.DictWriter(handle, fieldnames=fields)
        out.writeheader()
        out.writerows(rows)
    for group in ("both", "only3", "only4", "neither"):
        all_rows = [r for r in rows if r["group"] == group]
        valid = [r for r in all_rows if "early_window_s" in r]
        print(
            group,
            len(all_rows),
            "paired traces",
            len(valid),
            "first same tool",
            sum(r["same_initial_tool_count"] > 0 for r in valid),
            "first same command",
            sum(r["same_initial_command_count"] > 0 for r in valid),
        )
        print("milestones", Counter(r.get("non_success_trace") for r in valid))
        for arm in (3, 4):
            print(
                arm,
                {
                    k: median(r[f"arm{arm}_{k}"] for r in valid)
                    for k in ("seconds", "steps", "visual_calls", "vla_calls", "early_visual", "early_vla")
                },
            )
    valid = [r for r in rows if "early_window_s" in r]
    for k in ("seconds", "steps", "visual_calls", "vla_calls", "early_visual", "early_vla"):
        print(k, rank_correlation(*[[r[f"arm{a}_{k}"] for r in valid] for a in (3, 4)]))
