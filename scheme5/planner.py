"""Use the original action-level planner; surface a task lesson on an observed stall."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

REACTIVE = Path("/home/wjzh/project/RSIVLA/Harness VLA/context_limit_retry/reproduction")
sys.path.insert(0, str(REACTIVE))
import run_qwen


def memory_text(entries):
    return "\n".join(json.dumps(
        {k: x[k] for k in ("action_class", "assessment", "lesson", "next_check")},
        ensure_ascii=False, separators=(",", ":")) for x in entries)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def near(a, b, tol):
    return (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple))
            and len(a) == len(b) == 3 and all(number(v) for v in [*a, *b])
            and math.dist(a, b) <= tol)


# Prefer explicitly recovery-oriented task lessons. A single generic match does
# not justify changing an otherwise unmodified action-level decision.
VOCAB = {
    "grasp": (r"grasp|pick", r"fail|unsuccess|unsucce|stagn|without|insufficient",
              r"re-?localiz|reposition|different|change|switch|alternat|new approach"),
    "release": (r"release|plac(e|ement)|deposit|drop", r"fail|unsuccess|without|repeat|retry|re-?attempt",
                r"re-?localiz|reposition|adjust|re-?approach|re-?grasp|different"),
    "move": (r"reposition|approach|moving|movement|placement", r"stagn|ineffect|repeat|without|unsuccess|fail",
             r"re-?localiz|different|switch|adjust|change|re-?approach"),
}


def recovery_lesson(entries, kind):
    ranked = []
    for i, entry in enumerate(entries):
        lesson = entry["lesson"].lower()
        features = [bool(re.search(pattern, lesson)) for pattern in VOCAB[kind]]
        if all(features):
            matches = sum(len(re.findall(pattern, lesson)) for pattern in VOCAB[kind])
            ranked.append((matches, i))
    if ranked:
        return max(ranked)[1]
    return None


class EvidenceGate:
    """Stateful only within an episode; native recorded steps can be replayed."""
    def __init__(self, task_lessons):
        self.lessons = task_lessons
        self.previous = None
        self.fired = False
        self.low_grasps = []

    def observe(self, name, args, result):
        if self.fired or not isinstance(result, dict):
            return None
        if result.get("terminated") or result.get("truncated"):
            self.previous = None
            return None
        if name not in {"pi0_pick","release","move_to"}:
            if name in {"rotate_pitch","rotate_wrist","move_pose","pi0_doubled","set_gripper"}:
                self.previous = None
            return None
        # Live view_env_state nests raw primitive telemetry under log; offline
        # states.json holds the exact same fields at the top level.
        logged = result.get("log") or result
        cmd = logged.get("command") or args
        out = logged.get("result") or {}
        idx = result.get("step", result.get("step_idx"))
        pos = (result.get("state") or {}).get("robot0_eef_pos")
        prev = self.previous
        self.previous = (name, idx, cmd, out, pos)
        if name == "pi0_pick":
            diag = out.get("diagnostics") or {}
            threshold = diag.get("lift_thresh", cmd.get("lift_thresh", 0.05))
            lift = out.get("peak_lift_m")
            exhausted = number(out.get("max_chunks")) and out["max_chunks"] > 0 and out.get("chunks_used") == out["max_chunks"]
            if (out.get("success") is False and exhausted and number(lift)
                    and number(threshold) and 0 <= lift < threshold):
                self.low_grasps = (self.low_grasps + [(idx, lift, threshold)])[-3:]
                severe = len(self.low_grasps) >= 2 and all(g[1] < 0.01 for g in self.low_grasps[-2:])
                if severe or len(self.low_grasps) == 3:
                    event = self._event("grasp", "grasp_repeated_below_required_lift",
                        {"grasp_steps_lifts_targets": self.low_grasps[-2:] if severe else list(self.low_grasps)})
                    if event:
                        return event
            else:
                self.low_grasps = []
        if (not prev or prev[0] != name or type(idx) is not int or prev[1] != idx-1
                or not near(prev[4], pos, 0.012)):
            return None
        oldcmd, old = prev[2], prev[3]
        # A changed tool input (including target, tolerance, prompt or budget)
        # is a different strategy; allow it to proceed without intervention.
        if {k:v for k,v in oldcmd.items() if k != "action"} != {k:v for k,v in cmd.items() if k != "action"}:
            return None
        evidence = {"consecutive_steps":[prev[1],idx], "eef_change_m":round(math.dist(prev[4], pos),4)}
        if name=="pi0_pick":
            if not all(x.get("success") is False and number(x.get("max_chunks")) and
                       x["max_chunks"]>0 and x.get("chunks_used")==x["max_chunks"] for x in (old,out)):
                return None
            lifts=[x.get("peak_lift_m") for x in (old,out)]
            if not all(number(v) for v in lifts) or lifts[1]>lifts[0]+0.01:
                return None
            evidence["lift_m"]=lifts
            kind="grasp"
        elif name=="release":
            values=[old.get("final_gripper_opening"),out.get("start_gripper_opening"),out.get("final_gripper_opening")]
            if not all(number(v) and v>0 for v in values) or max(values)-min(values)>0.002:
                return None
            evidence["gripper_openings_m"]=values
            kind="release"
        else:
            tol=cmd.get("tol",0.012)
            errors=[x.get("final_dist_m") for x in (old,out)]
            if not number(tol) or tol<=0 or not all(number(v) and v>tol for v in errors):
                return None
            if not all(number(x.get("max_steps")) and x["max_steps"]>0 and
                       x.get("steps_used")==x["max_steps"] for x in (old,out)):
                return None
            if errors[0]-errors[1] > tol:
                return None
            evidence.update(residuals_m=errors, tolerance_m=tol)
            kind="move"
        return self._event(kind, kind+"_repeat_without_progress", evidence)

    def _event(self, kind, reason, evidence):
        i=recovery_lesson(self.lessons,kind)
        if i is None:
            return None
        self.fired=True
        selected=self.lessons[i]
        return dict(reason=reason,memory_index=i,lesson=selected["lesson"],
                    next_check=selected["next_check"],evidence=evidence)


class MemoryQwenLoop(run_qwen.LocalQwenLoop):
    def solve(self, *, user_message, **kwargs):
        bank_path=Path(os.environ["FUSION_BANK"])
        raw=bank_path.read_bytes()
        if bank_path.stem != hashlib.sha256(raw).hexdigest():
            raise ValueError("Unexpected experience bank digest")
        bank=json.loads(raw)
        action_memory=memory_text(bank["action"])
        self.gate=EvidenceGate(bank["task"])
        self.audit=Path(os.environ.get("FUSION_AUDIT_LOG") or
                        (Path(sys.argv[sys.argv.index("--output-dir")+1])/"gate_events.jsonl"))
        self.record({"event":"init","action_sha256":sha(action_memory),
                     "task_sha256":sha(memory_text(bank["task"]))})
        if action_memory.strip():
            user_message += ("\n\nPrior reflections from this evaluation arm\n"
                             "Use relevant lessons and check their assumptions against current observations.\n\n"
                             + action_memory)
        return super().solve(user_message=user_message, **kwargs)

    def record(self, event):
        with self.audit.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event,ensure_ascii=False)+"\n")

    def _build_agent(self, system_prompt, toolkit):
        execute=toolkit.execute_tool
        def guarded(name, args):
            ret=execute(name,args)
            event=self.gate.observe(name,args,ret.result)
            if event:
                self.record(dict(event="intervention",tool=name,**event))
                observation = ("Consecutive grasp attempts exhausted the action budget and failed to reach their requested lift heights."
                               if event["reason"] == "grasp_repeated_below_required_lift" else
                               "A repeated physical attempt with unchanged parameters produced no observed progress.")
                note=(observation + " Check the current observation before retrying. Prior task-level lesson: "
                      + event["lesson"] + " Check: " + event["next_check"])
                ret.content_blocks.append({"type":"text","text":note})
            return ret
        toolkit.execute_tool=guarded
        return super()._build_agent(system_prompt,toolkit)


if __name__ == "__main__":
    run_qwen.LocalQwenLoop=MemoryQwenLoop
    run_qwen.http_rpc.HttpRpcClient=run_qwen.ModelRpcClient
    run_qwen.cli.build_planner=run_qwen.build_local_planner
    raise SystemExit(run_qwen.cli.main())
