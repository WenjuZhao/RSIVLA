"""Exercise the scheme-five recovery gate with recorded tool-return shapes."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from five_arm_self import planner
from five_arm_self.planner import EvidenceGate


LESSONS = [
    {
        "action_class": "episode",
        "assessment": "failure",
        "lesson": "If a grasp repeatedly fails, reposition and try a different approach.",
        "next_check": "Check whether the target actually lifted.",
    },
    {
        "action_class": "episode",
        "assessment": "failure",
        "lesson": "If placement repeatedly fails after release, relocalize the target and adjust the approach.",
        "next_check": "Inspect the target object and its position relative to the basket.",
    },
]


class Episode:
    def __init__(self, lessons=LESSONS):
        self.gate = EvidenceGate(lessons)
        self.step = 0
        self.events = []

    def action(self, name, args, result, position, *, fingers=None, terminated=False, truncated=False):
        self.step += 1
        observation = {
            "step": self.step,
            "state": {
                "robot0_eef_pos": list(position),
                "object_names": ["basket_1", "butter_1", "milk_1"],
            },
            "terminated": terminated,
            "truncated": truncated,
            "log": {
                "command": {"action": name, **args},
                "result": {**result, "terminated": terminated, "truncated": truncated},
            },
        }
        if fingers is not None:
            observation["state"]["robot0_gripper_qpos"] = list(fingers)
        event = self.gate.observe(name, args, observation)
        if event is not None:
            self.events.append(event)
        return event

    def pick(
        self,
        prompt="pick up the butter",
        *,
        success=True,
        budget=20,
        lift=None,
        position=(0.03, -0.10, 0.08),
        fingers=None,
    ):
        return self.action(
            "pi0_pick",
            {"prompt": prompt, "max_chunks": budget, "lift_thresh": 0.05, "gripper_closed_thresh": 0.06},
            {
                "name": "pick",
                "instruction": prompt,
                "success": success,
                "chunks_used": 8 if success else budget,
                "max_chunks": budget,
                "peak_lift_m": lift if lift is not None else (0.07 if success else 0.0),
                "final_gripper_opening": 0.039 if success else 0.078,
                "diagnostics": {"lift_thresh": 0.05, "gripper_closed_thresh": 0.06},
            },
            position,
            fingers=fingers,
        )

    def release(self, position=(0.07, 0.22, 0.14), **status):
        return self.action(
            "release",
            {"max_steps": 20},
            {
                "name": "release",
                "steps_used": 20,
                "start_gripper_opening": 0.039,
                "peak_gripper_opening": 0.078,
                "final_gripper_opening": 0.078,
            },
            position,
            **status,
        )


class RecoveryGateTests(unittest.TestCase):
    def test_repeated_nonterminal_pick_and_release_can_use_one_own_lesson(self):
        ep = Episode()
        ep.pick()
        ep.release()
        self.assertEqual(ep.events, [])
        self.assertEqual(ep.gate.first_release_step, 2)

        ep.pick(position=(0.09, 0.23, 0.09))
        self.assertEqual(ep.events, [])
        event = ep.release(position=(0.075, 0.22, 0.11))
        self.assertIsNotNone(event)
        self.assertEqual(event["lesson"], LESSONS[1]["lesson"])
        self.assertEqual(event["next_check"], LESSONS[1]["next_check"])
        self.assertTrue(event["evidence"])
        for _ in range(2):
            ep.pick(position=(0.09, 0.23, 0.09))
            ep.release()
        self.assertEqual(ep.events, [event])

    def test_changed_placement_or_target_gets_its_own_attempt(self):
        for prompt, position in (
            ("pick up the butter", (0.18, -0.09, 0.14)),
            ("pick up the milk", (0.07, 0.22, 0.14)),
        ):
            with self.subTest(prompt=prompt, position=position):
                ep = Episode()
                ep.pick()
                ep.release()
                ep.pick(prompt)
                ep.release(position)
                self.assertEqual(ep.events, [])
                ep.pick(prompt)
                self.assertIsNotNone(ep.release(position))

    def test_nonterminal_change_of_method_leaves_room_for_a_new_placement(self):
        ep = Episode()
        ep.pick()
        ep.release()
        ep.action(
            "pi0_doubled",
            {"prompt": "push the butter into the basket", "max_chunks": 15},
            {"success": False, "task_success": False, "chunks_used": 15, "max_chunks": 15},
            (0.06, 0.23, 0.12),
        )
        ep.pick()
        ep.release()
        self.assertEqual(ep.events, [])

    def test_grasp_hint_waits_for_third_weak_grasp_on_the_same_target(self):
        ep = Episode()
        self.assertIsNone(ep.pick(success=False))
        self.assertIsNone(ep.pick("pick up the yellow butter", success=False, budget=15))
        event = ep.pick("lift the butter", success=False, budget=18)
        self.assertIsNotNone(event)
        self.assertEqual(event["lesson"], LESSONS[0]["lesson"])

    def test_budget_exhaustion_with_sufficient_gripper_lift_has_a_distinct_grasp_hint(self):
        ep = Episode()
        ep.gate.observe = Mock(return_value=None)
        for lift in (0.052, 0.056, 0.054):
            ep.pick(success=False, lift=lift)
        model_replies, journal = self.model_replies(ep)
        self.assertEqual([row["reason"] for row in journal], ["grasp_repeated_without_verified_pick"])
        self.assertEqual([i for i, s in enumerate(model_replies) if LESSONS[0]["lesson"] in s], [2])
        self.assertIn("whether the intended object actually moved", model_replies[2])

    def test_set_gripper_open_counts_as_placement_only_when_joints_confirm_opening(self):
        closed = (0.018, -0.019)
        opened = (0.038, -0.040)
        for before, after, confirmed in (
            (closed, opened, True),
            (None, opened, False),
            (closed, None, False),
            (opened, opened, False),
        ):
            with self.subTest(before=before, after=after):
                ep = Episode()
                for _ in range(2):
                    ep.pick(fingers=before)
                    ep.action(
                        "set_gripper",
                        {"gripper": -1, "steps": 15},
                        {"name": "set_gripper", "gripper": -1.0, "steps": 15},
                        (0.07, 0.22, 0.14),
                        fingers=after,
                    )
                self.assertEqual(ep.gate.first_release_step, 2 if confirmed else None)
                self.assertEqual(
                    [event["lesson"] for event in ep.events], [LESSONS[1]["lesson"]] if confirmed else []
                )

    def test_improved_grasp_or_different_object_does_not_trigger_old_failures(self):
        ep = Episode()
        ep.pick(success=False)
        ep.pick(success=False)
        ep.pick(success=False, lift=0.025)
        ep.pick("pick up the milk", success=False)
        ep.pick("pick up the milk", success=False)
        self.assertEqual(ep.events, [])

    def test_successfully_lifting_after_failure_resets_weak_grasp_history(self):
        ep = Episode()
        ep.pick(success=False)
        ep.pick(success=False)
        ep.pick()
        ep.pick(success=False)
        ep.pick(success=False)
        self.assertEqual(ep.events, [])

    def test_first_unsatisfied_release_can_be_followed_by_success_on_a_new_method(self):
        ep = Episode()
        ep.pick()
        ep.release()
        ep.pick("pick up the butter from the basket rim", success=False, budget=20)
        ep.pick("pick up the butter", success=False, budget=15)
        ep.action(
            "pi0_doubled",
            {"prompt": "push the butter into the basket", "max_chunks": 20},
            {"success": True, "task_success": True, "chunks_used": 11, "max_chunks": 20},
            (0.0, 0.24, 0.19),
            terminated=True,
        )
        self.assertEqual(ep.events, [])

    def test_unsatisfied_release_on_its_own_is_not_a_grasp_and_place_cycle(self):
        ep = Episode()
        for _ in range(4):
            ep.release()
        self.assertEqual(ep.events, [])

    def test_terminal_release_does_not_trigger_a_recovery_hint(self):
        for terminal_flag in ("terminated", "truncated"):
            with self.subTest(terminal_flag=terminal_flag):
                ep = Episode()
                ep.pick()
                ep.release()
                ep.pick(position=(0.09, 0.23, 0.09))
                ep.release(**{terminal_flag: True})
                self.assertEqual(ep.events, [])

    def test_empty_first_wave_has_no_task_lesson_to_inject(self):
        ep = Episode([])
        for _ in range(3):
            ep.pick()
            ep.release()
        self.assertEqual(ep.gate.first_release_step, 2)
        self.assertEqual(ep.events, [])

    def model_replies(self, ep):
        from pydantic_ai.models.test import TestModel
        from rpent.tools.toolkit import ToolResult

        frames = [call.args for call in ep.gate.observe.call_args_list]
        loop = planner.MemoryQwenLoop(model=TestModel(), dashboard_events=None)
        loop.gate = EvidenceGate(LESSONS)
        journal = []
        loop.record = journal.append
        execute = Mock(side_effect=[ToolResult(name, result) for name, _, result in frames])
        toolkit = SimpleNamespace(
            state=None,
            get_tools_spec=lambda: [{"name": "pi0_pick"}, {"name": "release"}],
            execute_tool=execute,
        )
        with patch.object(planner.legacy.run_qwen, "install_episode_file_tools"):
            agent = loop._build_agent("Pick the butter and place it in the basket.", toolkit)
        tools = agent.toolsets[0].tools
        replies = [tools[name].function(**args) for name, args, _ in frames]
        self.assertEqual(execute.call_count, len(frames))
        return replies, journal

    def test_planner_tool_output_contains_one_visual_check_and_its_own_recovery_lesson(self):
        for terminal_on_first_release in (False, True):
            with self.subTest(terminal_on_first_release=terminal_on_first_release):
                ep = Episode()
                ep.gate.observe = Mock(return_value=None)
                ep.pick()
                ep.release(terminated=terminal_on_first_release)
                if not terminal_on_first_release:
                    ep.pick()
                    ep.release()
                    ep.pick()
                    ep.release(terminated=True)
                model_replies, journal = self.model_replies(ep)
                checks = [i for i, text in enumerate(model_replies) if planner.PLACEMENT_CHECK in text]
                lessons = [i for i, text in enumerate(model_replies) if LESSONS[1]["lesson"] in text]
                if terminal_on_first_release:
                    self.assertEqual((checks, lessons, journal), ([], [], []))
                else:
                    self.assertEqual(checks, [1])
                    self.assertEqual(lessons, [3])
                    self.assertEqual([row["event"] for row in journal], ["placement_check", "intervention"])


if __name__ == "__main__":
    unittest.main()
