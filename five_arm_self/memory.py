"""Commit experience derived exclusively from this campaign's own scheme-five rollouts."""

import json
from pathlib import Path

from four_arm.online_memory import digest, save_immutable

SCOPES = ("task", "action")


def record_reflection(cell, outcome, scope):
    if scope not in SCOPES or cell.arm != 5:
        raise ValueError("Expected a scheme-five cell and its task or action reviewer")
    if outcome["verdict"] not in ("success", "failure"):
        return None, {"status": "skipped", "reason": outcome["reason"]}
    from five_arm_self.review import validated_lesson

    archive = Path(outcome["archive"])
    run = archive / "run-1"
    protocol = json.loads((run / "protocol.json").read_bytes())
    run_id = json.loads((run / "run.json").read_bytes())["run_id"]
    score = json.loads((run / "episode/summary.json").read_bytes())
    if (
        (protocol["arm"], protocol["suite"], protocol["task"], protocol["scene_seed"])
        != (5, cell.suite, cell.task, cell.seed)
        or run_id != outcome["run_id"]
        or protocol["memory_sha256"] != outcome["snapshot_sha256"]
        or score["verdict"] != outcome["verdict"]
    ):
        raise ValueError(f"Wrong source rollout for scheme-five experience: {run}")
    return validated_lesson(cell, outcome, scope)


class WaveMemory:
    """Publish one immutable, two-scope input before either scene of a wave starts."""

    def __init__(self, root, cells):
        self.root = Path(root)
        self.cells = cells
        if not cells or len(cells) % 2 or any(c.arm != 5 for c in cells):
            raise ValueError("Expected pairs of scheme-five scenes in study order")
        self.root.mkdir(parents=True, exist_ok=True)
        self.wave = 0
        self.lessons = {scope: [] for scope in SCOPES}
        self.write_bank()

    @property
    def current(self):
        return self.cells[2 * self.wave : 2 * self.wave + 2]

    @property
    def bank(self):
        return self.root / f"wave-{self.wave + 1:03d}.json"

    def write_bank(self):
        if self.current:
            save_immutable(self.bank, self.lessons)

    def advance(self, scores):
        while self.current and all(c.key in scores for c in self.current):
            self.write_bank()
            checksum = digest(self.bank.read_bytes())
            additions = {scope: [] for scope in SCOPES}
            sources = []
            for cell in self.current:
                outcome = scores[cell.key]
                if outcome["snapshot_sha256"] != checksum or outcome["wave"] != self.wave + 1:
                    raise ValueError(f"Incorrect pre-wave snapshot for {cell.key}")
                source = {
                    "cell": cell.key,
                    "archive": outcome["archive"],
                    "run_id": outcome.get("run_id"),
                    "verdict": outcome["verdict"],
                    "reflections": {},
                }
                for scope in SCOPES:
                    lesson, details = record_reflection(cell, outcome, scope)
                    source["reflections"][scope] = details
                    if lesson is not None:
                        additions[scope].append(lesson)
                sources.append(source)
            commit = {
                "arm": 5,
                "wave": self.wave + 1,
                "input_sha256": checksum,
                "prior_count": {s: len(self.lessons[s]) for s in SCOPES},
                "sources": sources,
                "lessons_added": additions,
            }
            save_immutable(self.root / f"commit-{self.wave + 1:03d}.json", commit)
            for scope in SCOPES:
                self.lessons[scope].extend(additions[scope])
            self.wave += 1
            self.write_bank()
        if not self.current:
            save_immutable(self.root / "final.json", self.lessons)

    def audit_frontier(self, scores):
        self.write_bank()
        if any(c.key in scores for c in self.cells[2 * (self.wave + 1) :]):
            raise ValueError("Scored a scene before the preceding scheme-five wave committed")
