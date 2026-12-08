"""CPU checks of queue admission and a scheduled pair's actual worker input contract."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import five_arm_self
from five_arm_self import episode, run, worker


def write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(value))


class QueueTests(unittest.TestCase):
    def test_fusion_worker_routes_the_planner_child_to_its_own_entry(self):
        services = episode.native.frozen.run_one
        command = ["python", "-u", "run_qwen.py", "--test-argument"]
        with (
            patch.dict(os.environ, RSIVLA_ARM="5"),
            patch.object(sys, "argv", [episode.__file__]),
            patch.object(services, "run_planner", return_value=7) as spawn,
            patch.object(services, "main", side_effect=lambda: services.run_planner(command)),
        ):
            self.assertEqual(episode.main(), 7)
        spawn.assert_called_once_with(["python", "-u", episode.__file__, "planner", "--test-argument"])

    def test_planner_child_selects_the_independent_loop_and_keeps_native_stop_and_seeding(self):
        own_planner = SimpleNamespace(MemoryQwenLoop=object())
        qwen = SimpleNamespace(
            api_loop=object(),
            http_rpc=SimpleNamespace(),
            ModelRpcClient=object(),
            cli=SimpleNamespace(),
            build_local_planner=object(),
        )
        qwen.cli.main = lambda: qwen.LocalQwenLoop
        seed = Mock()
        env = dict(
            RSIVLA_ARM="5",
            RSIVLA_MASTER="17",
            SUITE="libero_object_task",
            TASK="2",
            SEED="3",
            RSIVLA_EPISODE="/episode",
        )
        with (
            patch.dict(os.environ, env),
            patch.object(sys, "argv", [episode.__file__, "planner"]),
            patch.object(sys, "path", list(sys.path)),
            patch.object(five_arm_self, "planner", own_planner, create=True),
            patch.dict(sys.modules, {"run_qwen": qwen, "qwen_seed": seed}),
            patch("qwen_terminal.native_stop.native_stop", return_value=nullcontext()) as native_stop,
        ):
            self.assertIs(episode.main(), own_planner.MemoryQwenLoop)
        native_stop.assert_called_once_with(qwen.api_loop)
        seed.install_planner.assert_called_once_with(
            qwen,
            base_seed=17,
            suite=env["SUITE"],
            task=2,
            scene_seed=3,
            journal=Path("/episode/qwen_requests.jsonl"),
        )

    def test_shared_gpu_predecessor_must_finalize_and_release_its_lock(self):
        with TemporaryDirectory() as temp:
            predecessor = Path(temp)
            write(predecessor / "plan.json", {"method": "test"})
            checksum = run.base.sha256(predecessor / "plan.json")
            complete = {"status": "complete", "active": {}, "planned": 800, "assessed": 800}
            for delta in (
                {"status": "running"},
                {"status": "paused"},
                {"assessed": 799},
                {"active": {"4": {}}},
            ):
                write(predecessor / "progress.json", {**complete, **delta})
                self.assertFalse(run.predecessor_complete(predecessor, checksum))
            write(predecessor / "progress.json", complete)
            with run.base.paired.try_lock(predecessor / "coordinator.lock"):
                self.assertFalse(run.predecessor_complete(predecessor, checksum))
            self.assertTrue(run.predecessor_complete(predecessor, checksum))
            write(predecessor / "plan.json", {"method": "changed"})
            with self.assertRaises(ValueError):
                run.predecessor_complete(predecessor, checksum)

    def test_shared_idle_verifies_plan_and_only_queued_mode_waits_for_predecessor(self):
        campaign = run.Campaign.__new__(run.Campaign)
        campaign.args = SimpleNamespace(after=Path("four-arm"))
        plan = {"gpu_schedule": "shared_idle", "predecessor_plan_sha256": "frozen"}
        with (
            patch.object(campaign, "publish"),
            patch.object(run, "predecessor_complete", side_effect=AssertionError("unexpected wait")) as wait,
            patch.object(run, "plan_for", return_value=plan) as validate,
            patch.object(run.online.Campaign, "run", autospec=True) as dispatch,
        ):
            campaign.wait_then_run(plan)
            validate.assert_called_once_with(campaign.args)
            dispatch.assert_called_once_with(campaign)
            dispatch.reset_mock()

            validate.return_value = {**plan, "predecessor_plan_sha256": "changed"}
            with self.assertRaises(ValueError):
                campaign.wait_then_run(plan)
            dispatch.assert_not_called()
            wait.assert_not_called()

            queued = {**plan, "gpu_schedule": "after_predecessor"}
            validate.return_value = queued
            wait.side_effect = [False, True]
            with patch.object(run.time, "sleep") as sleep:
                campaign.wait_then_run(queued)
            sleep.assert_called_once()
            self.assertEqual(wait.call_count, 2)
            dispatch.assert_called_once_with(campaign)

    def test_queued_controller_dispatches_own_snapshots_and_restores_earlier_wave(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            output, archives = root / "campaign", root / "raw"
            output.mkdir()
            archives.mkdir()
            args = SimpleNamespace(
                output=output,
                archives=archives,
                master_seed=20261128,
                max_attempts=2,
                repeats=1,
                resume=False,
            )
            cells = run.load_cells()[:4]
            with run.base.paired.try_lock(output / "coordinator.lock") as lock:
                campaign = run.Campaign(args, cells, lock)

                def simulated_execution(command, **opts):
                    self.assertEqual(Path(command[3]), run.ENTRY)
                    parser = argparse.ArgumentParser()
                    for flag in ("arm", "task", "seed", "master-seed", "gpu", "repeats"):
                        parser.add_argument("--" + flag, type=int)
                    parser.add_argument("--suite")
                    for flag in ("output", "bank"):
                        parser.add_argument("--" + flag, type=Path)
                    parsed = parser.parse_args(command[4:])
                    cell = next(c for c in cells if c.suite == parsed.suite and c.task == parsed.task)
                    stage = root / f"stage-{cell.scene}"
                    stage.mkdir()
                    with patch.dict(os.environ, opts["env"]):
                        env, sha = worker.campaign_snapshot(parsed, stage, {"rgb": cell.rgb})
                    self.assertEqual(
                        json.loads(Path(env["FUSION_BANK"]).read_bytes()), {"task": [], "action": []}
                    )
                    target = parsed.output
                    protocol = {
                        "arm": 5,
                        "suite": parsed.suite,
                        "task": parsed.task,
                        "scene_seed": parsed.seed,
                        "master_seed": args.master_seed,
                        "historical_initial_rgb": cell.rgb,
                        "gpu": {"index": parsed.gpu},
                        "memory_sha256": sha,
                    }
                    write(target / "protocol.json", protocol)
                    write(target / "run-1/protocol.json", protocol)
                    write(target / "run-1/run.json", {"run_id": cell.key})
                    write(
                        target / "run-1/episode/summary.json",
                        {"verdict": "success", "initial_rgb_sha256": cell.rgb},
                    )
                    empty = hashlib.sha256(b"").hexdigest()
                    write(
                        target / "run-1/episode/gate_events.jsonl",
                        {"event": "init", "action_sha256": empty, "task_sha256": empty},
                    )
                    (target / f"{sha}.json").write_bytes(Path(env["FUSION_BANK"]).read_bytes())
                    write(
                        target / "status.json",
                        {"status": "complete", "planned": 1, "completed": 1, "verified": False},
                    )
                    return SimpleNamespace(pid=0)

                with patch.object(run.subprocess, "Popen", side_effect=simulated_execution):
                    for gpu, cell in enumerate(cells[:2]):
                        campaign.launch(cell, gpu)
                    for gpu in (1, 0):
                        job = campaign.active.pop(gpu)
                        campaign.record(job.cell, job.attempt)

                # This scheduler test substitutes only the validated reviewer output.
                def lesson(cell, outcome, scope):
                    return {"lesson": f"{cell.scene} {scope}"}, {"status": "ok"}

                with patch("five_arm_self.memory.record_reflection", side_effect=lesson):
                    campaign.advance()
                    self.assertEqual(campaign.candidates(), cells[2:])
                    expected = {s: [{"lesson": f"{c.scene} {s}"} for c in cells[:2]] for s in run.SCOPES}
                    self.assertEqual(json.loads(campaign.memory.bank.read_bytes()), expected)
                    args.resume = True
                    restored = run.Campaign(args, cells, lock)
                    self.assertEqual(restored.results, campaign.results)
                    self.assertEqual(restored.memory.lessons, expected)


if __name__ == "__main__":
    unittest.main()
