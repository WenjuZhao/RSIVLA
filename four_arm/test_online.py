"""CPU regressions for cold-start RSI scheduling and memory provenance."""

import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from four_arm import episode, online_episode, online_memory
from four_arm.run_batch import Cell


HERE = Path(__file__).resolve().parent


class ScenePlanTests(unittest.TestCase):
    def test_plan_only_contains_scene_inputs_in_training_order(self):
        document = json.loads((HERE / "scenes.json").read_bytes())
        self.assertEqual(set(document), {"scenes"})
        expected = [
            (f"libero_object_{suite}", task, seed)
            for suites in (("task", "swap"), ("lan", "object"))
            for seed in range(3, 8)
            for task in range(10)
            for suite in suites
        ]
        self.assertEqual([(s["suite"], s["task"], s["seed"]) for s in document["scenes"]], expected)
        for scene in document["scenes"]:
            self.assertEqual(set(scene), {"suite", "task", "seed", "rgb"})
            self.assertRegex(scene["rgb"], r"^[0-9a-f]{64}$")

    def test_episode_requires_its_own_bank_and_serializes_empty_prompt_memory(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, FOUR_ARM_ONLINE_ROOT=directory):
            staging = Path(directory)
            for arm in (3, 4):
                bank = staging / f"memory/arm-{arm}/wave-001.json"
                bank.parent.mkdir(parents=True)
                bank.write_text('{"task":[],"action":[]}')
                cell = f"libero_object_task_0_3/arm-{arm}"
                attempt = staging / f"episodes/{cell}/attempt-0001"
                attempt.mkdir(parents=True)
                receipt = {
                    "campaign": directory,
                    "cell": cell,
                    "wave": 1,
                    "bank": str(bank),
                    "snapshot_sha256": hashlib.sha256(bank.read_bytes()).hexdigest(),
                }
                (attempt / "input.json").write_text(json.dumps(receipt))
                args = SimpleNamespace(
                    arm=arm, bank=bank, suite="libero_object_task", task=0, seed=3, output=attempt / "cell"
                )
                env, digest = online_episode.campaign_snapshot(args, staging, {"rgb": "a" * 64})
                self.assertEqual(Path(env["RSI_MEMORY_SNAPSHOT"]).read_bytes(), b"")
                self.assertEqual(digest, hashlib.sha256(b"").hexdigest())
                args.bank = None
                with self.assertRaises(ValueError):
                    online_episode.campaign_snapshot(args, staging, {"rgb": "a" * 64})

                args.bank = bank
                for data in (
                    {"task": [{"lesson": "unearned"}], "action": []},
                    {"task": [], "action": [{"lesson": "unearned"}]},
                ):
                    bank.write_text(json.dumps(data))
                    receipt["snapshot_sha256"] = hashlib.sha256(bank.read_bytes()).hexdigest()
                    (attempt / "input.json").write_text(json.dumps(receipt))
                    with self.assertRaises(ValueError):
                        online_episode.campaign_snapshot(args, staging, {"rgb": "a" * 64})


class WaveMemoryTests(unittest.TestCase):
    def setUp(self):
        storage = TemporaryDirectory()
        self.addCleanup(storage.cleanup)
        self.root = Path(storage.name)
        self.cells = {
            arm: [
                Cell(f"{suite}_{task}_3", arm, suite, task, 3, "a" * 64)
                for task in range(3)
                for suite in ("libero_object_task", "libero_object_swap")
            ]
            for arm in (3, 4)
        }

        def simulated_reflection(cell, outcome):
            if outcome["verdict"] == "inconclusive":
                return None, {"reason": "planner_watchdog"}
            return self.lesson(cell), {"run_id": outcome["run_id"]}

        self.reflection = patch.object(online_memory, "record_reflection", side_effect=simulated_reflection)
        self.reflection.start()
        self.addCleanup(self.reflection.stop)

    def memory(self, arm):
        return online_memory.WaveMemory(self.root / f"arm-{arm}", arm, self.cells[arm])

    @staticmethod
    def lesson(cell):
        return {
            "action_class": "episode" if cell.arm == 3 else "grasp",
            "assessment": "success",
            "lesson": f"Test lesson for {cell.key}",
            "next_check": "Observe the object",
        }

    @staticmethod
    def outcome(cell, bank, verdict="success"):
        return {
            "verdict": verdict,
            "run_id": f"test-{cell.scene}-{cell.arm}",
            "archive": f"/test/{cell.key}",
            "snapshot_sha256": hashlib.sha256(bank.read_bytes()).hexdigest(),
        }

    def test_empty_start_wave_barrier_and_separate_arms(self):
        task, action = self.memory(3), self.memory(4)
        empty = {"task": [], "action": []}
        self.assertEqual(json.loads(task.bank.read_bytes()), empty)
        self.assertEqual(json.loads(action.bank.read_bytes()), empty)
        first, second = self.cells[3][:2]
        scores = {second.key: self.outcome(second, task.bank)}
        task.advance(scores)
        self.assertEqual(task.wave, 0)
        self.assertEqual(json.loads(task.bank.read_bytes()), empty)
        scores[first.key] = self.outcome(first, task.bank)
        task.advance(scores)
        self.assertEqual(task.wave, 1)
        self.assertEqual(
            json.loads(task.bank.read_bytes()),
            {"task": [self.lesson(first), self.lesson(second)], "action": []},
        )

        action.advance(scores)
        self.assertEqual(action.wave, 0)
        self.assertEqual(json.loads(action.bank.read_bytes()), empty)
        left, right = self.cells[4][:2]
        scores.update(
            {
                left.key: self.outcome(left, action.bank, "failure"),
                right.key: self.outcome(right, action.bank, "inconclusive"),
            }
        )
        action.advance(scores)
        self.assertEqual(json.loads(action.bank.read_bytes()), {"task": [], "action": [self.lesson(left)]})

    def test_restart_is_idempotent_and_rejects_changed_snapshot(self):
        memory = self.memory(3)
        scores = {c.key: self.outcome(c, memory.bank) for c in self.cells[3][:2]}
        memory.advance(scores)
        expected = memory.bank.read_bytes()
        resumed = self.memory(3)
        resumed.advance(scores)
        resumed.advance(scores)
        self.assertEqual(resumed.wave, 1)
        self.assertEqual(resumed.bank.read_bytes(), expected)
        resumed.bank.write_bytes(b'{"task":[],"action":[]}')
        with self.assertRaises(ValueError):
            self.memory(3).advance(scores)


class ReflectionTests(unittest.TestCase):
    def test_scored_trace_uses_seeded_reviewer_and_only_first_lesson(self):
        source = HERE.parent / "qwen_terminal/validation/arm3/run-1/episode"
        with TemporaryDirectory() as working:
            archive = Path(working)
            output = archive / "run-1/episode"
            output.mkdir(parents=True)
            shutil.copyfile(source.parent / "protocol.json", output.parent / "protocol.json")
            for name in (
                "summary.json",
                "configuration.json",
                "states.json",
                "run.log",
                "qwen_requests.jsonl",
            ):
                shutil.copyfile(source / name, output / name)
            (transcript,) = source.glob("transcript_*.json")
            shutil.copyfile(transcript, output / transcript.name)
            config = json.loads((source / "configuration.json").read_bytes())
            review = {
                "scope": "task",
                "outcome": "success",
                "lessons": [
                    {
                        "action_class": "episode",
                        "assessment": "success",
                        "evidence_ids": ["episode"],
                        "lesson": "Check for progress before changing strategy.",
                        "next_check": "Verify that the object moved.",
                    },
                    {
                        "action_class": "episode",
                        "assessment": "uncertain",
                        "evidence_ids": ["episode"],
                        "lesson": "Review the grasp if progress stops.",
                        "next_check": "Inspect the gripper.",
                    },
                ],
            }
            response = {
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": json.dumps(review)},
                    }
                ]
            }
            with patch.object(episode.reflection, "_local_post", return_value=response) as post:
                episode.reflect_on_rollout(output, "task", "http://127.0.0.1:9090/v1", 20261128)
            post.assert_called_once()
            row = json.loads((output / "qwen_requests.jsonl").read_text().splitlines()[-1])
            seed_parts = [
                "rsivla-qwen-v1",
                20261128,
                config["suite"],
                config["task"],
                config["seed"],
                "reflection",
                1,
            ]
            seed_hash = hashlib.sha256(json.dumps(seed_parts, separators=(",", ":")).encode()).digest()
            self.assertEqual(row["seed"], int.from_bytes(seed_hash[:4], "big") & 0x7FFFFFFF)
            self.assertEqual(post.call_args.args[1]["seed"], row["seed"])
            self.assertEqual(row["role"], "reflection")
            cell = Cell("test", 3, config["suite"], config["task"], config["seed"], "a" * 64)
            result = {"archive": str(archive), "verdict": "success"}
            lesson, details = online_memory.record_reflection(cell, result)
            self.assertEqual(details["status"], "ok", details)
            self.assertEqual(lesson, {k: v for k, v in review["lessons"][0].items() if k != "evidence_ids"})
            wire_path = output / "reflection_wire.json"
            saved = json.loads(wire_path.read_bytes())
            changed = json.loads(wire_path.read_bytes())
            changed["decisions"][0]["message"]["content"] = "Different review"
            wire_path.write_text(json.dumps(changed))
            self.assertEqual(online_memory.record_reflection(cell, result)[1]["status"], "invalid")
            saved["request"]["seed"] += 1
            wire_path.write_text(json.dumps(saved))
            self.assertEqual(online_memory.record_reflection(cell, result)[1]["status"], "invalid")


if __name__ == "__main__":
    unittest.main()
