"""Regression checks for the empty-start experiment's data boundaries."""

import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from four_arm import episode, online_episode


class OnlineEpisodeTests(unittest.TestCase):
    def test_only_qwen_survives_until_after_reflection(self):
        services = episode.native.frozen.run_one
        qwen, sim = object(), object()
        closed = set()

        def fake_rollout():
            services.wait_for_qwen("http://127.0.0.1:10/v1", qwen, [])
            services.stop_services([sim, qwen])
            return 0

        def fake_reflection(*args):
            self.assertEqual(closed, {sim})
            self.assertEqual(args[1:], ("action", "http://127.0.0.1:10/v1", 42))
            raise RuntimeError("interrupted reflection")

        with (
            patch.dict(
                os.environ, {"RSIVLA_ARM": "4", "RSIVLA_EPISODE": "/tmp/episode", "RSIVLA_MASTER": "42"}
            ),
            patch.object(services, "wait_for_qwen", return_value={}),
            patch.object(services, "stop_services", side_effect=closed.update),
            patch.object(services, "stop_service", side_effect=closed.add),
            patch.object(episode.native, "main", side_effect=fake_rollout),
            patch.object(episode, "reflect_on_rollout", side_effect=fake_reflection),
            self.assertRaisesRegex(RuntimeError, "interrupted reflection"),
        ):
            episode.main()
        self.assertEqual(closed, {sim, qwen})

    def test_only_the_dispatched_arm_and_wave_supply_memory(self):
        with TemporaryDirectory() as temp, patch.dict(os.environ, {"FOUR_ARM_ONLINE_ROOT": temp}):
            campaign = Path(temp)
            path = campaign / "memory/arm-3/wave-001.json"
            path.parent.mkdir(parents=True)
            args = SimpleNamespace(arm=3, output=campaign / "cell", bank=path, suite="suite", task=1, seed=3)
            entry = {
                "action_class": "episode",
                "assessment": "success",
                "lesson": "Use the frame.",
                "next_check": "Check again.",
            }

            def dispatch(wave, task, action):
                args.bank = path.with_name(f"wave-{wave:03d}.json")
                raw = json.dumps({"task": task, "action": action}).encode()
                args.bank.write_bytes(raw)
                receipt = {
                    "campaign": temp,
                    "cell": "suite_1_3/arm-3",
                    "bank": str(args.bank),
                    "snapshot_sha256": hashlib.sha256(raw).hexdigest(),
                    "wave": wave,
                }
                (campaign / "input.json").write_text(json.dumps(receipt))

            dispatch(1, [], [])
            environment, digest = online_episode.campaign_snapshot(args, campaign, {})
            self.assertEqual(Path(environment["RSI_MEMORY_SNAPSHOT"]).read_bytes(), b"")
            self.assertEqual(digest, hashlib.sha256(b"").hexdigest())
            for wave, task, action in ((1, [entry], []), (2, [], [entry])):
                dispatch(wave, task, action)
                with self.assertRaises(ValueError):
                    online_episode.campaign_snapshot(args, campaign, {})
            dispatch(2, [entry], [])
            environment, _ = online_episode.campaign_snapshot(args, campaign, {})
            self.assertEqual(json.loads(Path(environment["RSI_MEMORY_SNAPSHOT"]).read_bytes()), entry)
            args.bank.write_bytes(b'{"task":[],"action":[]}')
            with self.assertRaisesRegex(ValueError, "receipt"):
                online_episode.campaign_snapshot(args, campaign, {})

    def test_scored_trace_to_seeded_reflection_and_bound_wire(self):
        reference = online_episode.ROOT / "qwen_terminal/validation/arm3/run-1/episode"
        with TemporaryDirectory() as temp:
            run = Path(temp)
            for name in (
                "summary.json",
                "states.json",
                "configuration.json",
                "run.log",
                "qwen_requests.jsonl",
            ):
                shutil.copy(reference / name, run / name)
            (transcript,) = reference.glob("transcript_*.json")
            shutil.copy(transcript, run / transcript.name)
            content = json.dumps(
                {
                    "scope": "task",
                    "outcome": "success",
                    "lessons": [
                        {
                            "action_class": "episode",
                            "assessment": "success",
                            "lesson": "Check alignment.",
                            "next_check": "Inspect the placement.",
                            "evidence_ids": ["episode"],
                        }
                    ],
                }
            )
            reply = {
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ]
            }
            with patch.object(episode.reflection, "_local_post", return_value=reply) as post:
                episode.reflect_on_rollout(run, "task", "http://127.0.0.1:10/v1", 20261128)
                post.assert_called_once()
                record = json.loads((run / "reflection.json").read_bytes())
                self.assertEqual((record["status"], record["raw_response"]), ("ok", content))
                journal = episode.compare.read_rows(run / "qwen_requests.jsonl")
                self.assertEqual([r["role"] for r in journal][-2:], ["planner", "reflection"])
                wire = json.loads((run / "reflection_wire.json").read_bytes())
                self.assertEqual(episode.qwen_seed._hash(wire["request"]), journal[-1]["request_sha256"])
                self.assertEqual(episode.qwen_seed._hash(wire["decisions"]), journal[-1]["response_sha256"])
                self.assertEqual(wire["request"]["temperature"], 0)
                self.assertEqual(wire["request"]["seed"], journal[-1]["seed"])
                score = json.loads((run / "summary.json").read_bytes())
                score.update(verdict="failure", reason="Exceeded time budget")
                (run / "summary.json").write_text(json.dumps(score))
                episode.reflect_on_rollout(run, "task", "http://127.0.0.1:10/v1", 20261128)
                post.assert_called_once()


if __name__ == "__main__":
    unittest.main()
