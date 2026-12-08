"""Publish conflict-resolved memory from two-scene waves of an individual RSI arm."""

import json
from pathlib import Path

from conflict_rsi.resolver import resolve_with_audit
from four_arm.online_memory import WaveMemory as OriginalWaveMemory
from four_arm.online_memory import digest, record_reflection, save_immutable


def read(path):
    return json.loads(path.read_bytes())


class WaveMemory(OriginalWaveMemory):
    """Keep every verified raw lesson; only the resolver's active output reaches the planner."""

    def __init__(self, root, arm, cells):
        root = Path(root).resolve()
        self.campaign = root.parents[1]
        if root != self.campaign / "memory" / f"arm-{arm}":
            raise ValueError(
                "Each learning arm needs its own campaign memory directory"
            )

        super().__init__(root, arm, cells)
        self.raw_lessons = []

    def check_source(self, cell, outcome, wave, bank_sha, archive_root):
        """Check the dispatch receipt before reading a reflection from the scored archive."""
        if (outcome["wave"], outcome["snapshot_sha256"]) != (wave, bank_sha):
            raise ValueError(f"Unexpected input memory for {cell.key}")
        archive = Path(outcome["archive"]).resolve()
        attempt = archive.parent
        if (
            archive.name != "cell"
            or not attempt.name.startswith("attempt-")
            or attempt.parent != archive_root / cell.key
        ):
            raise ValueError(f"Foreign reflection archive for {cell.key}: {archive}")
        receipt = read(attempt / "input.json")
        if (
            receipt["campaign"],
            receipt["cell"],
            receipt["bank"],
            receipt["wave"],
            receipt["snapshot_sha256"],
        ) != (
            str(self.campaign),
            cell.key,
            str(self.bank.resolve()),
            wave,
            bank_sha,
        ):
            raise ValueError(f"Unexpected reflection source receipt for {cell.key}")
        if outcome["verdict"] in ("success", "failure"):
            run = archive / "run-1"
            protocol = read(run / "protocol.json")
            provenance = protocol["runtimes"]["conflict_rsi"]
            if (
                (
                    provenance["campaign"],
                    provenance["scheme"],
                    provenance["wave"],
                    provenance["bank_sha256"],
                )
                != (str(self.campaign), f"{cell.arm}-2", wave, bank_sha)
                or (
                    protocol["arm"],
                    protocol["suite"],
                    protocol["task"],
                    protocol["scene_seed"],
                )
                != (self.arm, cell.suite, cell.task, cell.seed)
                or read(run / "run.json")["run_id"] != outcome["run_id"]
                or read(run / "episode/summary.json")["verdict"] != outcome["verdict"]
            ):
                raise ValueError(
                    f"Scored episode identity differs from the dispatch: {archive}"
                )

    def advance(self, scores):
        while self.current and all(cell.key in scores for cell in self.current):
            self.write_bank()
            bank_sha = digest(self.bank.read_bytes())
            wave = self.wave + 1
            archive_root = Path(read(self.campaign / "plan.json")["archive"]).resolve()
            additions, sources = [], []
            for cell in self.current:
                outcome = scores[cell.key]
                self.check_source(cell, outcome, wave, bank_sha, archive_root)
                lesson, details = record_reflection(cell, outcome)
                source = {
                    "cell": cell.key,
                    "archive": outcome["archive"],
                    "run_id": outcome.get("run_id"),
                    "verdict": outcome["verdict"],
                    **details,
                }
                if lesson is not None:
                    additions.append(lesson)
                    source["raw_id"] = len(self.raw_lessons) + len(additions)
                sources.append(source)

            raw = self.raw_lessons + additions
            active, audit = resolve_with_audit(self.scope, raw)
            commit = {
                "arm": self.arm,
                "wave": wave,
                "input_sha256": bank_sha,
                "prior_active_count": len(self.lessons),
                "prior_raw_count": len(self.raw_lessons),
                "sources": sources,
                "raw_lessons_added": additions,
                "resolution": audit,
            }
            save_immutable(self.root / f"commit-{wave:03d}.json", commit)
            self.raw_lessons, self.lessons, self.wave = raw, active, wave
            self.write_bank()
        if not self.current:
            save_immutable(self.root / "final.json", {self.scope: self.lessons})
            save_immutable(self.root / "raw-final.json", {self.scope: self.raw_lessons})
