"""Ground post-release recovery in the current camera observation within the normal planning turn."""

import base64
from copy import deepcopy

from five_arm_self import planner as fusion
from run_qwen import LocalQwenLoop

PHYSICAL = {
    "move_to",
    "move_pose",
    "rotate_pitch",
    "rotate_wrist",
    "release",
    "set_gripper",
    "pi0_pick",
    "pi0_doubled",
}
STATES = ("at_source", "near_goal", "still_held", "unclear", "elsewhere")
GUIDANCE = (
    "The gripper opened, but the native goal is still pending. Inspect the current image. "
    "Identify the requested object relative to its source, the gripper and the basket. "
    "Choose the next action in this same planning turn: at_source, localize the intended object "
    "and regrasp; near_goal, correct the placement from its present position; still_held, adjust "
    "the approach and release; elsewhere, localize it at its observed position. If unclear, "
    "use one targeted wrist view or segmentation before deciding. If already moving toward "
    "the goal, let that method continue. Supply placement_state with your next physical action."
)


def add_decision_schema(specs):
    specs = deepcopy(specs)
    for spec in specs:
        if spec["name"] in PHYSICAL:
            schema = spec.setdefault("input_schema", {"type": "object"})
            schema.setdefault("properties", {})["placement_state"] = {
                "type": "string",
                "enum": list(STATES),
                "description": "When asked after placement, report the target location inferred from the current view.",
            }
    return specs


def attach_observation(toolkit, response, step):
    for name in ("agentview_high.png", "agentview_policy.png"):
        try:
            data = toolkit.state.load_bytes(name, step=step)
        except (LookupError, ValueError, OSError):
            continue
        if not data:
            continue
        response.content_blocks.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": base64.b64encode(data).decode("ascii"),
                },
            }
        )
        return name
    return None


class MemoryQwenLoop(fusion.MemoryQwenLoop):
    """Keep the action-memory baseline and use a visual decision at the first unresolved placement."""

    def _build_agent(self, system_prompt, toolkit):
        execute, specs = toolkit.execute_tool, toolkit.get_tools_spec
        toolkit.get_tools_spec = lambda: add_decision_schema(specs())
        pending = None
        checked = False
        placement_monitor = fusion.EvidenceGate([])

        def guarded(name, args):
            nonlocal checked, pending
            physical = name in PHYSICAL
            clean = dict(args)
            label = clean.pop("placement_state", None) if physical else None
            response = execute(name, clean)
            result = response.result
            if not isinstance(result, dict):
                return response
            if pending is not None and physical and not result.get("error"):
                self.record(
                    {
                        "event": "placement_decision",
                        "source_step": pending,
                        "tool": name,
                        "reported_state": label if label in STATES else "unspecified",
                        "step": result.get("step"),
                    }
                )
                pending = None
            event = self.gate.observe(name, clean, result)
            if result.get("terminated") or result.get("truncated"):
                return response
            if not checked:
                placement_monitor.observe(name, clean, result)
            if not checked and placement_monitor.first_release_step is not None:
                checked = True
                pending = placement_monitor.first_release_step
                image = attach_observation(toolkit, response, pending)
                self.record({"event": "placement_diagnosis", "step": pending, "image": image})
                note = (
                    GUIDANCE
                    if image
                    else GUIDANCE + " The scene frame is unavailable here. Request one current view."
                )
                response.content_blocks.append({"type": "text", "text": note})
                if not self.gate.fired:
                    event = self.gate._event("release", "first_unresolved_placement", {"step": pending})
            if event:
                self.record({"event": "intervention", "tool": name, **event})
                feedback = fusion.OBSERVATIONS.get(
                    event["reason"], "Verify your visual diagnosis before acting."
                )
                response.content_blocks.append(
                    {
                        "type": "text",
                        "text": f"{feedback} Prior task-level lesson: {event['lesson']} Check: {event['next_check']}",
                    }
                )
            return response

        toolkit.execute_tool = guarded
        return LocalQwenLoop._build_agent(self, system_prompt, toolkit)
