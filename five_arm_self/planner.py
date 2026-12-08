"""Give the single-trajectory planner feedback on unresolved grasp and placement attempts."""

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re

from scheme5 import planner as legacy


PLACEMENT_CHECK = (
    "The gripper opened after a reported grasp and the environment goal is still pending. "
    "Use the camera observation to check which object was moved and where it is relative to the goal."
)
PLACEMENT_RADIUS_M = 0.03
OBSERVATIONS = {
    "placement_repeated_without_goal": (
        "Two grasps requested the same object and were followed by releases near the same position. "
        "The goal is still pending. Check object identity and placement in the image."
    ),
    "grasp_repeated_below_required_lift": (
        "Three grasp attempts on the same requested target used their budgets without reaching the requested lift."
    ),
    "grasp_repeated_without_verified_pick": (
        "Three grasp attempts on the same requested target exhausted their budgets and reported failure. "
        "Check whether the intended object actually moved with the gripper."
    ),
    "move_repeat_without_progress": "Repeated moves with the same settings failed to reach the target.",
}


def requested_object(prompt, names):
    """Identify the named pickup target, excluding source and destination phrases."""
    subject = re.split(r"\b(?:from|into|inside|onto|in|near|beside)\b", prompt.lower(), maxsplit=1)[0]
    words = " " + " ".join(re.findall(r"[a-z0-9]+", subject)) + " "
    matches = []
    for name in names:
        if isinstance(name, str):
            label = re.sub(r"_\d+$", "", name).replace("_", " ").lower()
            if label and f" {label} " in words:
                matches.append(name)
    return matches[0] if len(matches) == 1 else None


def finger_opening(state):
    fingers = state.get("robot0_gripper_qpos")
    if isinstance(fingers, (list, tuple)) and len(fingers) == 2 and all(map(legacy.number, fingers)):
        return abs(fingers[0] - fingers[1])
    return None


@dataclass(frozen=True)
class Placement:
    target: str
    pick_step: int
    release_step: int
    xy: tuple[float, float]


class EvidenceGate(legacy.EvidenceGate):
    def __init__(self, task_lessons):
        super().__init__(task_lessons)
        self.first_release_step = None
        self.last_step = 0
        self.finished = False
        self.reset_attempts()

    def reset_attempts(self):
        self.pick = None
        self.placement = None
        self.grasp_target = None
        self.last_opening = None
        self.failed_grasps = []
        self.previous = None

    def observe(self, name, args, result):
        if self.fired or self.finished:
            return None
        if name not in {
            "pi0_pick",
            "pi0_doubled",
            "release",
            "move_to",
            "move_pose",
            "rotate_pitch",
            "rotate_wrist",
            "set_gripper",
        }:
            return None
        if not isinstance(result, dict) or result.get("error"):
            self.reset_attempts()
            return None
        if result.get("terminated") or result.get("truncated"):
            self.finished = True
            return None

        step = result.get("step", result.get("step_idx"))
        if type(step) is not int or step <= self.last_step:
            return None
        if step != self.last_step + 1:
            self.reset_attempts()
        self.last_step = step
        logged = result.get("log") or result
        if not isinstance(logged, dict):
            self.reset_attempts()
            return None
        cmd = logged.get("command") or args
        out = logged.get("result") or {}
        if (
            not isinstance(cmd, dict)
            or not isinstance(out, dict)
            or cmd.get("action", name) != name
            or out.get("error")
            or result.get("terminated") is not False
            or result.get("truncated") is not False
        ):
            self.reset_attempts()
            return None
        state = result.get("state") or {}
        prior_opening = self.last_opening
        self.last_opening = finger_opening(state)
        if name == "move_to":
            # Preserve detection of consecutive identical moves that exhaust their budgets.
            return super().observe(name, args, result)
        self.previous = None
        if name == "pi0_pick":
            return self.observe_pick(step, cmd, out, state)
        if name == "release":
            start, end = out.get("start_gripper_opening"), out.get("final_gripper_opening")
        elif name == "set_gripper" and legacy.number(out.get("gripper")) and out["gripper"] < 0:
            start, end = prior_opening, self.last_opening
        else:
            if name == "pi0_doubled":
                self.reset_attempts()
            return None
        opened = legacy.number(start) and legacy.number(end) and end - start > 0.002
        return self.observe_release(step, state, opened)

    def observe_pick(self, step, cmd, out, state):
        prompt = " ".join(str(cmd.get("prompt") or out.get("instruction") or "").lower().split())
        target = requested_object(prompt, state.get("object_names") or [])
        if self.placement and target != self.placement.target:
            self.placement = None
        self.pick = None
        if out.get("success") is True:
            self.pick = (target, step)
            self.failed_grasps.clear()
            return None

        threshold = (out.get("diagnostics") or {}).get("lift_thresh", cmd.get("lift_thresh", 0.05))
        lift, budget = out.get("peak_lift_m"), out.get("max_chunks")
        # Revised prompts, budgets and approach moves get to run. Only judge their returned lift.
        grasp_target = target or prompt
        if grasp_target != self.grasp_target:
            self.failed_grasps.clear()
        self.grasp_target = grasp_target
        if not (
            prompt
            and out.get("success") is False
            and legacy.number(budget)
            and budget > 0
            and out.get("chunks_used") == budget
            and legacy.number(lift)
            and legacy.number(threshold)
            and threshold > 0
            and lift >= 0
        ):
            self.failed_grasps.clear()
            return None
        if self.failed_grasps:
            _, last_lift, last_threshold = self.failed_grasps[-1]
            if last_lift < last_threshold and lift > last_lift + 0.01:
                self.failed_grasps.clear()
        self.failed_grasps = (self.failed_grasps + [(step, lift, threshold)])[-3:]
        if len(self.failed_grasps) == 3:
            all_low = all(height < requested for _, height, requested in self.failed_grasps)
            return self._event(
                "grasp",
                "grasp_repeated_below_required_lift" if all_low else "grasp_repeated_without_verified_pick",
                {"grasp_steps_lifts_targets": list(self.failed_grasps)},
            )
        return None

    def observe_release(self, step, state, opened):
        pick, self.pick = self.pick, None
        if not pick or not opened:
            return None
        if self.first_release_step is None:
            self.first_release_step = step
        target, pick_step = pick
        pos = state.get("robot0_eef_pos")
        if (
            not target
            or not isinstance(pos, (tuple, list))
            or len(pos) != 3
            or not all(map(legacy.number, pos))
        ):
            self.placement = None
            return None
        current = Placement(target, pick_step, step, tuple(pos[:2]))
        prior, self.placement = self.placement, current
        if prior is None or prior.target != target or math.dist(prior.xy, current.xy) > PLACEMENT_RADIUS_M:
            return None
        return self._event(
            "release",
            "placement_repeated_without_goal",
            {
                "requested_object": target,
                "pick_steps": [prior.pick_step, pick_step],
                "release_steps": [prior.release_step, step],
                "release_eef_xy_m": [prior.xy, current.xy],
            },
        )


class MemoryQwenLoop(legacy.run_qwen.LocalQwenLoop):
    def solve(self, *, user_message, **kwargs):
        path = Path(os.environ["FUSION_BANK"])
        raw = path.read_bytes()
        if path.stem != hashlib.sha256(raw).hexdigest():
            raise ValueError("Unexpected experience bank digest")
        bank = json.loads(raw)
        actions = legacy.memory_text(bank["action"])
        self.gate = EvidenceGate(bank["task"])
        self.audit = Path(os.environ["FUSION_AUDIT_LOG"])
        self.record(
            {
                "event": "init",
                "action_sha256": legacy.sha(actions),
                "task_sha256": legacy.sha(legacy.memory_text(bank["task"])),
            }
        )
        if actions.strip():
            user_message += (
                "\n\nPrior reflections from this evaluation arm\n"
                "Use relevant lessons and check their assumptions against current observations.\n\n" + actions
            )
        return super().solve(user_message=user_message, **kwargs)

    def record(self, event):
        with self.audit.open("a") as log:
            print(json.dumps(event, ensure_ascii=False), file=log)

    def _build_agent(self, system_prompt, toolkit):
        execute = toolkit.execute_tool

        def guarded(name, args):
            response = execute(name, args)
            previous_check = self.gate.first_release_step
            event = self.gate.observe(name, args, response.result)
            if previous_check != self.gate.first_release_step:
                self.record({"event": "placement_check", "step": self.gate.first_release_step, "tool": name})
                response.content_blocks.append({"type": "text", "text": PLACEMENT_CHECK})
            if event:
                self.record({"event": "intervention", "tool": name, **event})
                note = (
                    f"{OBSERVATIONS[event['reason']]} Prior task-level lesson: {event['lesson']} "
                    f"Check: {event['next_check']}"
                )
                response.content_blocks.append({"type": "text", "text": note})
            return response

        toolkit.execute_tool = guarded
        return super()._build_agent(system_prompt, toolkit)
