"""Wave barrier, archived raw lessons, independent arms and deterministic reconstruction."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from conflict_rsi import memory


class MemoryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.campaign = Path(temp.name) / "campaign"
        self.campaign.mkdir()
        self.archives = Path(temp.name) / "archives"
        memory.save_immutable(
            self.campaign / "plan.json", {"archive": str(self.archives)}
        )
        self.cells = {
            arm: [
                SimpleNamespace(
                    arm=arm, key=f"s_{task}_3/arm-{arm}", suite="s", task=task, seed=3
                )
                for task in range(4)
            ]
            for arm in (3, 4)
        }
        # Isolate publication/retention from the independently tested resolver rules.
        mock = patch.object(memory, "resolve_with_audit", side_effect=self.resolve)
        mock.start()
        self.addCleanup(mock.stop)
        mock = patch.object(memory, "record_reflection", side_effect=self.reflect)
        mock.start()
        self.addCleanup(mock.stop)

    @staticmethod
    def reflect(cell, outcome):
        if outcome["verdict"] == "inconclusive":
            return None, {"status": "skipped", "reason": outcome["reason"]}
        return {
            "action_class": "episode" if cell.arm == 3 else "localize",
            "assessment": "success",
            "lesson": f"source {cell.key}",
            "next_check": "inspect the target",
        }, {"status": "ok"}

    @staticmethod
    def resolve(scope, lessons):
        # Simulate an active policy composed from two retained raw source lessons.
        return lessons[:1], {
            "raw_count": len(lessons),
            "effective_count": min(1, len(lessons)),
        }

    def new(self, arm):
        return memory.WaveMemory(
            self.campaign / f"memory/arm-{arm}", arm, self.cells[arm]
        )

    def outcome(self, state, cell, verdict="success"):
        archive = self.archives / cell.key / "attempt-0001/cell"
        run = archive / "run-1"
        (run / "episode").mkdir(parents=True)
        sha = memory.digest(state.bank.read_bytes())
        wave = state.wave + 1
        memory.save_immutable(
            archive.parent / "input.json",
            {
                "campaign": str(self.campaign),
                "cell": cell.key,
                "bank": str(state.bank),
                "wave": wave,
                "snapshot_sha256": sha,
            },
        )
        memory.save_immutable(
            run / "protocol.json",
            {
                "arm": cell.arm,
                "suite": cell.suite,
                "task": cell.task,
                "scene_seed": cell.seed,
                "runtimes": {
                    "conflict_rsi": {
                        "campaign": str(self.campaign),
                        "scheme": f"{cell.arm}-2",
                        "wave": wave,
                        "bank_sha256": sha,
                    }
                },
            },
        )
        memory.save_immutable(run / "run.json", {"run_id": cell.key})
        memory.save_immutable(run / "episode/summary.json", {"verdict": verdict})
        return dict(
            archive=str(archive),
            run_id=cell.key,
            verdict=verdict,
            wave=wave,
            snapshot_sha256=sha,
            reason="planner_watchdog",
        )

    def test_barrier_and_source_order_separate_banks(self):
        task, action = self.new(3), self.new(4)
        self.assertEqual(memory.read(task.bank), {"task": [], "action": []})
        left, right = task.current
        scores = {right.key: self.outcome(task, right)}
        task.advance(scores)
        self.assertEqual(task.raw_lessons, [])
        scores[left.key] = self.outcome(task, left)
        task.advance(scores)
        self.assertEqual(
            [e["lesson"] for e in task.raw_lessons],
            [f"source {left.key}", f"source {right.key}"],
        )
        self.assertEqual(
            memory.read(task.bank), {"task": task.raw_lessons[:1], "action": []}
        )
        action.advance(scores)
        self.assertEqual(action.wave, 0)
        self.assertEqual(memory.read(action.bank), {"task": [], "action": []})
        commit = memory.read(task.root / "commit-001.json")
        self.assertEqual(commit["raw_lessons_added"], task.raw_lessons)
        self.assertEqual([s["raw_id"] for s in commit["sources"]], [1, 2])
        self.assertEqual(commit["resolution"], {"raw_count": 2, "effective_count": 1})
        skipped, scored = action.current
        scores[skipped.key] = self.outcome(action, skipped, "inconclusive")
        scores[scored.key] = self.outcome(action, scored)
        action.advance(scores)
        self.assertEqual(
            [e["lesson"] for e in action.raw_lessons], [f"source {scored.key}"]
        )
        self.assertEqual(
            memory.read(action.bank), {"task": [], "action": action.raw_lessons}
        )

    def test_restart_final_and_tampering(self):
        state = self.new(4)
        scores = {}
        while state.current:
            scores.update(
                {cell.key: self.outcome(state, cell) for cell in state.current}
            )
            state.advance(scores)
        self.assertEqual(
            memory.read(state.root / "raw-final.json")["action"], state.raw_lessons
        )
        self.assertEqual(
            memory.read(state.root / "final.json")["action"], state.lessons
        )
        restarted = self.new(4)
        restarted.advance(scores)
        self.assertEqual(restarted.lessons, state.lessons)
        self.assertEqual(restarted.raw_lessons, state.raw_lessons)
        (state.root / "commit-001.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "disagrees with reconstruction"):
            self.new(4).advance(scores)

    def test_refuses_foreign_archive_before_review(self):
        state = self.new(3)
        scores = {cell.key: self.outcome(state, cell) for cell in state.current}
        first = state.current[0]
        scores[first.key]["archive"] = str(Path("/unrelated/arm-3/attempt-0001/cell"))
        with self.assertRaisesRegex(ValueError, "Foreign reflection archive"):
            state.advance(scores)
        self.assertFalse((state.root / "commit-001.json").exists())
