"""Compare completed conflict-resolved trials with the same original arm and scene."""

from collections import Counter

ARMS = {3: "3-2", 4: "4-2"}


def paired_report(current, original):
    report = {}
    for arm, variant in ARMS.items():
        pairs = Counter()
        baseline_timeouts = current_timeouts = 0
        for cell, outcome in current.items():
            if not cell.endswith(f"/arm-{arm}"):
                continue
            baseline = original[cell]
            pairs[baseline["verdict"], outcome["verdict"]] += 1
            baseline_timeouts += baseline.get("reason") == "planner_watchdog"
            current_timeouts += outcome.get("reason") == "planner_watchdog"
        gained = sum(
            n
            for (old, new), n in pairs.items()
            if old != "success" and new == "success"
        )
        lost = sum(
            n
            for (old, new), n in pairs.items()
            if old == "success" and new != "success"
        )
        kept = pairs["success", "success"]
        report[variant] = {
            "paired_scenes": sum(pairs.values()),
            "baseline_success": kept + lost,
            "variant_success": kept + gained,
            "successes_gained": gained,
            "successes_lost": lost,
            "baseline_watchdogs": baseline_timeouts,
            "variant_watchdogs": current_timeouts,
            "verdict_transitions": {
                f"{a}_to_{b}": n for (a, b), n in sorted(pairs.items())
            },
        }
    return report
