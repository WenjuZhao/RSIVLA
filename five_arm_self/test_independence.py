"""Exercise independent fusion learning using a recorded trajectory and a stub reviewer."""

import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from four_arm.run_batch import Cell
from five_arm_self import memory, worker


ROOT = Path(__file__).resolve().parents[1]
SCOPES = ("task", "action")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trial_cell(task, suite="libero_object_task", seed=3):
    return Cell(f"{suite}_{task}_{seed}", 5, suite, task, seed, "a" * 64)


def stub_reviewer(url, payload, timeout):
    content = json.loads(payload["messages"][1]["content"])
    scope = content["scope"]
    item = (
        {"id": "episode", "action_class": "episode"} if scope == "task" else content["evidence"]["events"][0]
    )
    lesson = {
        "action_class": item["action_class"],
        "assessment": "success",
        "evidence_ids": [item["id"]],
        "lesson": f"Inspect the {scope} feedback before continuing.",
        "next_check": "Check that the object has moved.",
    }
    answer = {"scope": scope, "outcome": "success", "lessons": [lesson]}
    return {
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": json.dumps(answer)},
            }
        ]
    }


class FusionIndependenceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_first_wave_cannot_read_a_legacy_or_prefilled_bank(self):
        cell = trial_cell(0)
        memory_path = self.root / "memory/arm-5/wave-001.json"
        memory_path.parent.mkdir(parents=True)
        empty = {"task": [], "action": []}
        memory_path.write_text(json.dumps(empty))
        attempt = self.root / "episodes" / cell.key / "attempt-0001"
        attempt.mkdir(parents=True)
        receipt = {
            "campaign": str(self.root),
            "cell": cell.key,
            "wave": 1,
            "bank": str(memory_path),
            "snapshot_sha256": sha(memory_path),
        }
        staging = self.root / "staging"
        staging.mkdir()
        args = SimpleNamespace(
            arm=cell.arm,
            bank=memory_path,
            suite=cell.suite,
            seed=cell.seed,
            task=cell.task,
            output=attempt / "cell",
        )
        with patch.dict(os.environ, FIVE_ARM_SELF_ROOT=str(self.root)):
            (attempt / "input.json").write_text(json.dumps(receipt))
            env, _ = worker.campaign_snapshot(args, staging, {"rgb": cell.rgb})
            self.assertEqual(read(Path(env["FUSION_BANK"])), empty)
            foreign = self.root / "other-batch/wave-001.json"
            foreign.parent.mkdir()
            foreign.write_bytes(memory_path.read_bytes())
            args.bank = foreign
            with self.assertRaises(ValueError):
                worker.campaign_snapshot(args, staging, {"rgb": cell.rgb})
            args.bank = memory_path
            for scope in SCOPES:
                memory_path.write_text(json.dumps({**empty, scope: [{"lesson": "external"}]}))
                (attempt / "input.json").write_text(
                    json.dumps({**receipt, "snapshot_sha256": sha(memory_path)})
                )
                with self.assertRaises(ValueError):
                    worker.campaign_snapshot(args, staging, {"rgb": cell.rgb})

    def test_both_views_use_the_same_own_episode_and_distinct_seeded_requests(self):
        from five_arm_self import review

        source = ROOT / "speedup/validation/arm5/run-1"
        trial = self.root / "run-1"
        ep = trial / "episode"
        ep.mkdir(parents=True)
        for name in ("protocol.json", "run.json"):
            shutil.copyfile(source / name, trial / name)
        for name in ("run.log", "configuration.json", "states.json", "summary.json", "qwen_requests.jsonl"):
            shutil.copyfile(source / "episode" / name, ep / name)
        (transcript,) = (source / "episode").glob("transcript_*.json")
        shutil.copyfile(transcript, ep / transcript.name)
        protocol = read(trial / "protocol.json")
        cell = trial_cell(protocol["task"], protocol["suite"], protocol["scene_seed"])
        outcome = {
            "archive": str(self.root),
            "run_id": read(trial / "run.json")["run_id"],
            "verdict": "success",
            "snapshot_sha256": protocol["memory_sha256"],
        }

        with patch.object(review.reflection, "_local_post", side_effect=stub_reviewer) as post:
            review.reflect_on_rollout(ep, "http://127.0.0.1:9090/v1", protocol["master_seed"])
        self.assertEqual(post.call_count, 2)
        journal = [json.loads(line) for line in (ep / "qwen_requests.jsonl").read_text().splitlines()]
        audits = [row for row in journal if row["role"] == "reflection"]
        self.assertEqual([row["index"] for row in audits], [1, 2])
        self.assertEqual(len({row["seed"] for row in audits}), 2)
        for i, scope in enumerate(SCOPES):
            wire = read(ep / f"reflection_{scope}_wire.json")
            self.assertEqual(wire["request"]["seed"], audits[i]["seed"])
            self.assertEqual(json.loads(wire["request"]["messages"][1]["content"])["scope"], scope)
            lesson, details = memory.record_reflection(cell, outcome, scope)
            self.assertEqual(details["status"], "ok", details)
            self.assertIn(scope, lesson["lesson"])
        # A valid action response cannot stand in for the task response.
        task = ep / "reflection_task_wire.json"
        original = task.read_bytes()
        task.write_bytes((ep / "reflection_action_wire.json").read_bytes())
        self.assertIsNone(memory.record_reflection(cell, outcome, "task")[0])
        task.write_bytes(original)
        (trial / "protocol.json").write_text(json.dumps({**protocol, "arm": 4}))
        for scope in SCOPES:
            with self.assertRaisesRegex(ValueError, "source rollout"):
                memory.record_reflection(cell, outcome, scope)

    def test_completed_wave_order_and_independent_history_survive_resume(self):
        cells = [
            trial_cell(task, suite)
            for task in (0, 1)
            for suite in ("libero_object_task", "libero_object_swap")
        ]
        state = memory.WaveMemory(self.root, cells)
        first, second = cells[:2]
        snapshot = sha(state.bank)
        outcome = {
            "verdict": "success",
            "archive": str(self.root),
            "run_id": "test",
            "snapshot_sha256": snapshot,
            "wave": 1,
        }
        scores = {second.key: outcome}

        def example_lesson(cell, outcome, scope):
            return {"lesson": f"{scope}/{cell.key}"}, {"status": "ok"}

        with patch.object(memory, "record_reflection", side_effect=example_lesson):
            state.advance(scores)
            self.assertEqual(read(state.bank), {"task": [], "action": []})
            scores[first.key] = {**outcome, "verdict": "failure"}
            state.advance(scores)
            expected = {scope: [{"lesson": f"{scope}/{c.key}"} for c in (first, second)] for scope in SCOPES}
            self.assertEqual(read(state.bank), expected)
            resumed = memory.WaveMemory(self.root, cells)
            resumed.advance(scores)
            resumed.advance(scores)
            self.assertEqual(read(resumed.bank), expected)


if __name__ == "__main__":
    unittest.main()
