"""CPU regression checks for where the verifier cuts a seeded trajectory."""
import copy
from pathlib import Path
import unittest
from unittest.mock import patch

from qwen_terminal import verify


class VerificationTests(unittest.TestCase):
    def test_archived_terminal_request_is_included(self):
        root = verify.HERE.parent / "speedup/validation/arm3/run-1"
        _, data = verify.strict.episode_evidence(root)
        transcript = verify.read_transcript(root, data)
        marker, end = verify.terminal_boundary(data["native_steps"], transcript["messages"])
        prefix = verify.prefix_evidence(data, transcript, marker, end)
        self.assertEqual(marker["request"], 24)
        self.assertEqual(prefix["qwen_requests"][-1], data["qwen_requests"][23])
        self.assertEqual(prefix["transcript_messages"][-1]["tool_call_id"], marker["tool_call_id"])
        self.assertEqual(verify.server_evidence(root, data)["completed_requests"], 26)

        corrupted = copy.deepcopy(transcript["messages"])
        corrupted[end - 1]["tool_call_id"] = "call_23_0_0"
        with self.assertRaises(verify.strict.IncompleteEvidence):
            verify.terminal_boundary(data["native_steps"], corrupted)
        with self.assertRaises(verify.strict.IncompleteEvidence):
            verify.terminal_boundary(data["native_steps"], transcript["messages"][:end - 1])
        with self.assertRaises(verify.strict.IncompleteEvidence):
            verify.compare_runs(root, root)

    def test_failure_requires_every_request_and_tool_return(self):
        reference, candidate = Path("reference").resolve(), Path("candidate").resolve()
        original = {"protocol": {"arm": 3, "runtimes": {}}, "qwen_requests": ["q1", "q2"],
                    "native_steps": [{"step_idx": 0}], "outcome": {"verdict": "failure"}}
        variant = copy.deepcopy(original)
        variant["protocol"]["runtimes"]["native_stop"] = verify.native_manifest()
        message = {"finish": {"status": "failure", "_finish": True}, "messages": ["tool return"]}

        def evidence(path):
            return str(path), copy.deepcopy(original if path == reference else variant)

        with (patch.object(verify.strict, "episode_evidence", side_effect=evidence),
              patch.object(verify, "read_transcript", return_value=message),
              patch.object(verify, "server_evidence", side_effect=lambda p, d: {"log_sha256": str(p)}),
              patch.object(verify, "camera_evidence", return_value={}),
              patch.object(verify, "reflection_inputs", return_value={"task": {}, "action": {}})):
            identical = verify.compare_runs(reference, candidate)
            self.assertEqual((identical["status"], identical["scope"]), ("match", "complete_rollout"))
            variant["qwen_requests"].pop()
            changed = verify.compare_runs(reference, candidate)
            self.assertIn("qwen_requests", changed["first_difference_by_layer"])
            variant["qwen_requests"].append("q2")
            with patch.object(verify, "read_transcript", side_effect=[message, {**message, "messages": []}]):
                changed = verify.compare_runs(reference, candidate)
                self.assertIn("transcript", changed["first_difference_by_layer"])


if __name__ == "__main__":
    unittest.main()
