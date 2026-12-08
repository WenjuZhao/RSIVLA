"""Check placement diagnosis at the physical-tool boundary."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from six_arm_self import planner


class PlacementTest(unittest.TestCase):
    def make_loop(self):
        self.calls = []
        self.events = []
        self.loop = object.__new__(planner.MemoryQwenLoop)
        self.loop.gate = planner.fusion.EvidenceGate([])
        self.loop.record = self.events.append

        def execute(name, args):
            self.calls.append((name, args))
            return SimpleNamespace(result=self.result, content_blocks=[])

        self.kit = SimpleNamespace(
            execute_tool=execute,
            state=SimpleNamespace(load_bytes=Mock(return_value=b"camera")),
            get_tools_spec=lambda: [{"name": "release", "input_schema": {"type": "object"}}],
        )
        with patch.object(planner.LocalQwenLoop, "_build_agent", return_value=None):
            self.loop._build_agent("", self.kit)

    def action(self, name, args, native, done=False):
        self.result = dict(step=len(self.calls) + 1, terminated=done, truncated=False,
                           state={}, log={"command": {"action": name, **args}, "result": native})
        return self.kit.execute_tool(name, args)

    def test_a_pending_placement_uses_its_frame_even_after_an_earlier_lesson(self):
        self.make_loop()
        self.loop.gate.fired = True
        self.assertIn("placement_state", self.kit.get_tools_spec()[0]["input_schema"]["properties"])
        self.action("pi0_pick", {"prompt": "pick the butter"}, {"success": True})
        opened = dict(start_gripper_opening=0.01, final_gripper_opening=0.07)
        response = self.action("release", {}, opened)
        self.assertEqual([b["type"] for b in response.content_blocks], ["image", "text"])
        self.kit.state.load_bytes.assert_called_once_with("agentview_high.png", step=2)
        self.action("pi0_pick", {"prompt": "pick the butter", "placement_state": "at_source"}, {"success": True})
        self.assertNotIn("placement_state", self.calls[-1][1])
        self.assertEqual(self.events[-1]["reported_state"], "at_source")
        self.assertEqual(self.action("release", {}, opened).content_blocks, [])
        self.kit.state.load_bytes.assert_called_once()

    def test_native_success_does_not_request_recovery(self):
        self.make_loop()
        self.action("pi0_pick", {}, {"success": True})
        self.action("release", {}, dict(start_gripper_opening=0.01, final_gripper_opening=0.07), done=True)
        self.assertEqual(self.events, [])
        self.kit.state.load_bytes.assert_not_called()
