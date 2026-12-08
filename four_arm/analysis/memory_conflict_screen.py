"""Screen paired online trials for five specified within-arm memory conflicts.

A match requires the two original memory entries before dispatch and a logged observable
trigger. Physical events are proxies: finger position and tool-reported success do not
establish possession. Repeated release is counted across an intervening move. A match
does not establish which lesson was followed or whether it changed the outcome.
"""

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

analysis_dir = Path(__file__).resolve().parent
root = analysis_dir.parent / "results/online_20261128"
results = json.loads((root / "results.json").read_bytes())
scopes = {3: "task", 4: "action"}
rules = {
    3: {"release_retry_or_replan": (20, 92), "regrasp_or_check_release": (76, 105)},
    4: {
        "retry_or_switch_segmentation": (3, 46),
        "regrasp_or_verify": (51, 59),
        "backproject_or_reobserve": (96, 115),
    },
}
banks = {
    i: json.loads((root / f"memory/arm-{i}/final.json").read_bytes())[scope] for i, scope in scopes.items()
}


def read(path):
    return json.loads(path.read_bytes())


def physical_events(states):
    events = defaultdict(list)
    picked = False
    last_release = None
    moved = False
    for s in states:
        if s["terminated"] or s["truncated"]:
            break
        cmd, out = s.get("command") or {}, s.get("result") or {}
        name = cmd.get("action")
        step = s["step_idx"]
        if name == "pi0_pick":
            picked = out.get("success") is True
            diag = out.get("diagnostics") or {}
            ascent, lift = diag.get("post_min_ascent_m"), diag.get("lift_thresh")
            opening, closed = out.get("final_gripper_opening"), diag.get("gripper_closed_thresh")
            if (
                out.get("success") is False
                and None not in (ascent, lift, opening, closed)
                and ascent >= lift
                and opening <= closed
            ):
                events["regrasp_or_verify"].append(f"step {step}")
        if name == "pi0_doubled":
            picked = False
            last_release = None
        if name in ("move_to", "move_pose"):
            moved = True
        if name == "release":
            start, end = out.get("start_gripper_opening"), out.get("final_gripper_opening")
            if picked and None not in (start, end) and end - start > 0.002:
                events["regrasp_or_check_release"].append(f"step {step}")
            if moved and last_release is not None:
                events["release_retry_or_replan"].append(f"steps {last_release}-{step}")
            picked, moved, last_release = False, False, step
    return events


def check(item):
    key, result = item
    scene, arm = key.split("/arm-")
    arm = int(arm)
    dest = Path(result["archive"])
    w = result["wave"]
    scope = scopes[arm]
    bank_file = root / f"memory/arm-{arm}/wave-{w:03}.json"
    bank = read(bank_file)[scope]
    assert hashlib.sha256(bank_file.read_bytes()).hexdigest() == result["snapshot_sha256"]
    assert bank == banks[arm][: len(bank)]
    present = [rule for rule, pair in rules[arm].items() if max(pair) <= len(bank)]
    ev = defaultdict(list)
    available = []
    # For an exhausted infrastructure trial, also inspect any preceding attempts.
    archives = (
        [p / "cell" for p in sorted(dest.parent.parent.glob("attempt-*"))]
        if result.get("reason") == "infrastructure_attempts_exhausted"
        else [dest]
    )
    for a in archives:
        ep = a / "run-1/episode"
        f = ep / "states.json"
        log = ep / "run.log"
        if not f.exists() and not log.exists():
            continue
        if not (a / "rsi_memory.txt").exists():
            continue
        assert [json.loads(line) for line in (a / "rsi_memory.txt").read_text().splitlines()] == bank
        tag = a.parent.name
        if f.is_file():
            available.append(tag + "/states")
            for r, steps in physical_events(read(f)["steps"]).items():
                if r in present:
                    ev[r].extend(tag + " " + s for s in steps)
        if arm == 4 and log.is_file():
            available.append(tag + "/tools")
            for i, line in enumerate(log.open(errors="replace"), 1):
                if "[tool<] segment:" in line and re.search(r'"found"\s*:\s*false', line):
                    rs = ["backproject_or_reobserve"]
                    if "below min_score" in line:
                        rs.append("retry_or_switch_segmentation")
                    for r in rs:
                        if r in present:
                            ev[r].append(f"{tag} log:{i}")
    return dict(
        arm=arm,
        scene=scene,
        wave=w,
        outcome=result.get("reason", result["verdict"]),
        available=";".join(available),
        present=";".join(present),
        matched=";".join(sorted(ev)),
        evidence=json.dumps(dict(ev)),
        archive=str(dest),
    )


def main():
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(check, [(k, v) for k, v in results.items() if k.endswith(("/arm-3", "/arm-4"))]))
    out = analysis_dir / "memory_conflict_screen_200.csv"
    with out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for arm in (3, 4):
        for label, cond in [
            ("all", lambda r: True),
            ("present", lambda r: r["present"]),
            ("match", lambda r: r["matched"]),
            ("no trace", lambda r: not r["available"]),
        ] + [(k, lambda r, k=k: k in r["matched"]) for k in rules[arm]]:
            print(arm, label, Counter(r["outcome"] for r in rows if r["arm"] == arm and cond(r)))
        for rule in rules[arm]:
            candidates = [
                r for r in rows if r["arm"] == arm and rule in r["matched"] and r["outcome"] != "success"
            ]
            if candidates:
                x = candidates[0]
                print(
                    "sample", rule, x["scene"], x["wave"], x["outcome"], json.loads(x["evidence"])[rule][:1]
                )


if __name__ == "__main__":
    main()
