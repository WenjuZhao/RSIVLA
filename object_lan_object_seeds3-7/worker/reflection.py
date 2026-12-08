"""Generate a local Qwen reflection from a single already-scored LIBERO episode."""

import http.client
import json
import math
from pathlib import Path
import re
import time
from urllib.parse import urlsplit


MODEL = "Qwen3.8-27B"
OUTPUT_TOKENS = 640
TRACE_LIMIT = 40
ACTIONS = {
    "move_to": "move", "move_pose": "move", "rotate_wrist": "rotate",
    "rotate_pitch": "rotate", "pi0_pick": "grasp", "pi0_doubled": "contact",
    "set_gripper": "gripper", "release": "release", "segment": "localize",
    "back_project": "localize", "view_env_state": "observe", "read_image": "observe",
}
METRICS = ("steps_used", "max_steps", "chunks_used", "max_chunks", "peak_lift_m",
           "min_gripper_opening", "final_gripper_opening", "start_gripper_opening",
           "peak_gripper_opening", "final_dist_m", "final_err", "contact_skill_executed")
RETURN = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d \w+ \[api_loop\] \[tool<\] (\w+): (.*)")
COMMON = """You are the retrospective reviewer of one finished simulated robot episode.
The independent score and original user-visible goal are supplied. Record lessons that can
transfer to a different, unseen episode. Put the strongest actionable lesson first.
Only use the supplied evidence. If a cause is unobserved, choose uncertain and say what would
distinguish it. Never claim hidden object state, prescribe coordinates, name particular objects,
reuse a pose or motion recipe, or invent thresholds. Write concise, conditional guidance in English.
Return a JSON object with scope, outcome, and lessons (one to three). Each lesson has exactly
action_class, assessment (success, failure or uncertain), evidence_ids (one to three supplied
IDs), lesson (one short sentence), and next_check (one short, observable check).
Do not include IDs, step numbers, numerical thresholds or the specific goal objects in the
lesson or next_check text. Scope and outcome must match the supplied fields exactly."""
PROMPTS = {
    "task": """Review the overall strategy for this instruction. The phases are observed choices
of approach in chronological order. Repetition/return to an earlier approach suggests replanning
but does not prove the reason. Identify a reusable planning decision: when the broad approach
worked, stalled, or needed revision, and how a future planner could decide to continue or switch.
Use action_class episode and cite phase IDs or episode. Avoid attributing physical causes to
individual actions or substituting a generic stop-condition check for a strategy lesson.""",
    "action": """Review individual executed or perception actions. For each lesson cite the
corresponding trace ID and its action_class. Examine concrete feedback, distinguish a local
execution signal from achieving the goal, and suggest an actionable check or correction. Finger
closure and end-effector ascent alone cannot prove possession. Segment confidence does not prove
target identity. Avoid unobserved causes. If there are no action records, use episode/uncertain.""",
}


def _json_file(path, limit):
    with path.open("rb") as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{path.name} exceeds the evidence input bound")
    return json.loads(data)


def _numeric(value):
    return type(value) in (float, int) and math.isfinite(value)


def _metric_fields(source, keys):
    fields = {}
    for key in keys:
        val = source.get(key)
        if type(val) is bool:
            fields[key] = val
        elif _numeric(val):
            fields[key] = round(val, 4)
    return fields


def _physical(step):
    cmd = step.get("command") or {}
    action = ACTIONS.get(cmd.get("action"))
    if action is None:
        return None
    result = step.get("result") or {}
    event = {"action_class": action, **_metric_fields(result, METRICS)}
    if isinstance(result.get("success"), bool):
        event["primitive_reported_success"] = result["success"]
    if action == "grasp":
        event.update(_metric_fields(result.get("diagnostics") or {},
                                    ("descent_done", "post_min_ascent_m", "lift_thresh",
                                     "gripper_closed_thresh")))
    if action in ("move", "rotate") and _numeric(cmd.get("tol")):
        event["commanded_tolerance"] = cmd["tol"]
    if action == "gripper" and _numeric(cmd.get("gripper")):
        event["gripper_command"] = "close" if cmd["gripper"] > 0 else "open" if cmd["gripper"] < 0 else "hold"
    fingers = (step.get("state") or {}).get("robot0_gripper_qpos")
    if isinstance(fingers, list) and len(fingers) == 2 and all(_numeric(x) for x in fingers):
        event["finger_separation_m"] = round(sum(abs(x) for x in fingers), 4)
    event.update(_metric_fields(step, ("terminated", "truncated")))
    return event


def _log_field(text, field, pattern):
    match = re.search(r'"' + field + r'"\s*:\s*(' + pattern + r')(?=\s*[,}])', text)
    return match.group(1) if match else None


def _perception(name, text):
    event = {"action_class": ACTIONS[name], "operation": name}
    if name == "segment":
        found = _log_field(text, "found", r"true|false")
        score = _log_field(text, "score", r"-?[\d.]+(?:[eE][+-]?\d+)?")
        if found is not None:
            event["mask_found"] = found == "true"
        if score is not None and _numeric(float(score)):
            event["mask_score"] = round(float(score), 4)
    if name in ("segment", "back_project"):
        if re.search(r'"world_xyz"\s*:\s*\[', text):
            event["localization_available"] = True
        elif re.search(r'"world_xyz"\s*:\s*null', text):
            event["localization_available"] = False
    if re.search(r'"(?:world_error|error)"\s*:\s*"', text):
        event["tool_reported_error"] = True
    return event


def _trace(states, log):
    physical = {s["step_idx"]: event for s in states
                if isinstance(s.get("step_idx"), int) and (event := _physical(s)) is not None}
    events = []
    # Physical results come from the native per-action record, including when a log
    # line is clipped. Perception-only calls occur between these records.
    for line in log.splitlines():
        match = RETURN.match(line[:8000])
        if match is None:
            continue
        name, payload = match.groups()
        if name in ("segment", "back_project", "read_image", "view_env_state"):
            events.append(_perception(name, payload))
        elif name in ACTIONS:
            key = _log_field(payload, "step", r"\d+")
            if key is not None and int(key) in physical:
                for idx in sorted(i for i in physical if i <= int(key)):
                    events.append(physical.pop(idx))
    events.extend(physical[i] for i in sorted(physical))
    for idx, event in enumerate(events, 1):
        event["id"] = f"e{idx}"
    if len(events) > TRACE_LIMIT:
        # Chronological, evenly spaced sample covers both early and terminal work.
        indices = [round(i * (len(events) - 1) / (TRACE_LIMIT - 1)) for i in range(TRACE_LIMIT)]
        return [events[i] for i in indices], len(events)
    return events, len(events)


def _strategy(states, log):
    """Qualitative course of action; no per-step physical outcomes enter this arm."""
    phases = []
    after_grasp = False

    def add(approach):
        if phases and phases[-1]["approach"] == approach:
            phases[-1]["consecutive_calls"] += 1
        else:
            phases.append({"id": f"p{len(phases) + 1}", "approach": approach, "consecutive_calls": 1})

    for line in log.splitlines():
        match = RETURN.match(line[:8000])
        if not match:
            continue
        name, _ = match.groups()
        if name == "pi0_pick":
            add("attempt_grasp")
            after_grasp = True
        elif name == "release":
            add("attempt_release")
            after_grasp = False
        elif name in ("move_to", "move_pose"):
            add("reposition_after_grasp_attempt" if after_grasp else "approach_or_reposition")
        else:
            label = {"read_text_file": "review_reference_or_record", "list_dir": "look_for_reference",
                     "view_env_state": "inspect_scene", "read_image": "inspect_scene",
                     "back_project": "localize_from_camera", "segment": "localize_from_camera",
                     "rotate_wrist": "reorient", "rotate_pitch": "reorient", "set_gripper": "adjust_grip",
                     "pi0_doubled": "attempt_contact_skill", "finish": "conclude"}.get(name)
            if label:
                add(label)
    if not phases:
        # Preserve the observed action order if a short run ended without planner log events.
        for step in states:
            action = ACTIONS.get((step.get("command") or {}).get("action"))
            if action:
                add(action)
    limit = 32
    if len(phases) > limit:
        indices = [round(i * (len(phases) - 1) / (limit - 1)) for i in range(limit)]
        return [phases[i] for i in indices], len(phases)
    return phases, len(phases)


def _stop_condition(summary, end):
    if end.get("terminated"):
        return "native_goal_met"
    if end.get("truncated"):
        return "native_truncation"
    reason = str(summary.get("reason", "")).lower()
    for word, description in (("context", "context_budget"), ("time budget", "time_budget"),
                              ("turns", "turn_budget"), ("retries", "retry_budget"),
                              ("goal unsatisfied", "planner_ended_goal_unsatisfied")):
        if word in reason:
            return description
    return "goal_unmet_cause_unknown"


def _rollout_log(log, end):
    if not (end.get("terminated") or end.get("truncated")):
        return log, "full_nonterminal_episode"
    terminal_name = (end.get("command") or {}).get("action")
    lines = log.splitlines(keepends=True)
    for index, line in enumerate(lines):
        match = RETURN.match(line[:8000])
        if match and match[1] == terminal_name:
            step = _log_field(match[2], "step", r"\d+")
            if step is not None and int(step) == end["step_idx"]:
                return "".join(lines[:index + 1]), "through_first_native_terminal"
    # Without an anchor there is no sound ordering for log-only events. The
    # native record still gives both reviewers every recorded action through the goal.
    return "", "native_actions_only_unaligned_terminal"


def extract_evidence(episode_dir, scope, *, verdict=None):
    directory = Path(episode_dir)
    summary_path = directory / "summary.json"
    summary = _json_file(summary_path, 512_000) if summary_path.is_file() else {}
    score = summary.get("verdict", verdict)
    if score not in ("success", "failure") or (verdict is not None and score != verdict):
        raise ValueError("A completed, consistent scorer verdict is required")
    if scope not in PROMPTS:
        raise ValueError("Unknown reflection scope")
    states = _json_file(directory / "states.json", 16_000_000)["steps"]
    if not isinstance(states, list) or not states:
        raise ValueError("Missing native episode records")
    end_idx = next((i for i, s in enumerate(states) if s.get("terminated") or s.get("truncated")),
                   len(states) - 1)
    states = states[:end_idx + 1]
    if (states[-1].get("terminated") is True) != (score == "success"):
        raise ValueError("Native terminal signal disagrees with the supplied verdict")
    goal = (states[0].get("extras") or {}).get("task_language")
    if not isinstance(goal, str) or not goal.strip():
        raise ValueError("Missing original task instruction")
    episode = {"id": "episode", "goal": goal.strip()[:1000], "outcome": score,
               "stop_condition": _stop_condition(summary, states[-1]),
               "physical_actions": sum(bool(s.get("command")) for s in states)}
    evidence = {"episode": episode}
    with (directory / "run.log").open("rb") as stream:
        log = stream.read(16_000_001)
    if len(log) > 16_000_000:
        raise ValueError("run.log exceeds the evidence input bound")
    log, coverage = _rollout_log(log.decode("utf-8", errors="replace"), states[-1])
    episode["log_coverage"] = coverage
    if log:
        episode["turns_used"] = sum(" [api_loop] === turn " in line for line in log.splitlines())
        episode["tool_calls"] = sum(" [api_loop] [tool>] " in line for line in log.splitlines())
    if scope == "action":
        events, total = _trace(states, log)
        evidence.update(events=events, total_events=total)
    else:
        phases, total = _strategy(states, log)
        evidence.update(phases=phases, total_phases=total)
    return evidence


def _endpoint(base_url):
    url = urlsplit(base_url)
    if (url.scheme != "http" or url.hostname not in ("localhost", "127.0.0.1", "::1")
            or url.username or url.password or url.query or url.fragment or url.path.rstrip("/") != "/v1"):
        raise ValueError("Reflection requires a local HTTP /v1 Qwen endpoint")
    return base_url.rstrip("/") + "/chat/completions"


def _local_post(url, payload, timeout_s):
    target = urlsplit(url)
    connection = http.client.HTTPConnection(target.hostname, target.port, timeout=timeout_s)
    try:
        connection.request("POST", target.path, json.dumps(payload).encode(),
                           {"Content-Type": "application/json"})
        reply = connection.getresponse()
        text = reply.read(256_001)
        if len(text) > 256_000:
            raise ValueError("Reflection response exceeded its size limit")
        if reply.status != 200:
            detail = text.decode("utf-8", errors="replace").strip()[:400]
            raise RuntimeError(f"Local Qwen returned HTTP {reply.status}: {detail}")
        return json.loads(text)
    finally:
        connection.close()


def _references(scope, evidence):
    if scope == "task":
        return {"episode": "episode", **{p["id"]: "episode" for p in evidence["phases"]}}
    return {e["id"]: e["action_class"] for e in evidence["events"]} or {"episode": "episode"}


def _schema(scope, evidence):
    refs = _references(scope, evidence)
    branches = []
    for action in sorted(set(refs.values())):
        assessments = (["uncertain"] if scope == "action" and action == "episode"
                       else ["success", "failure", "uncertain"])
        properties = {"action_class": {"type": "string", "enum": [action]},
                      "assessment": {"type": "string", "enum": assessments},
                      "evidence_ids": {"type": "array", "minItems": 1, "maxItems": 3,
                                       "items": {"type": "string", "enum": [
                                           key for key, cls in refs.items() if cls == action]}},
                      "lesson": {"type": "string", "minLength": 4, "maxLength": 320},
                      "next_check": {"type": "string", "minLength": 4, "maxLength": 320}}
        branches.append({"type": "object", "properties": properties, "required": list(properties),
                         "additionalProperties": False})
    return {"type": "object", "additionalProperties": False,
            "properties": {"scope": {"type": "string", "enum": [scope]},
                           "outcome": {"type": "string", "enum": [evidence["episode"]["outcome"]]},
                           "lessons": {"type": "array", "minItems": 1, "maxItems": 3,
                                       "items": {"anyOf": branches}}},
            "required": ["scope", "outcome", "lessons"]}


def _validate(content, scope, evidence):
    raw = content.strip()
    if raw.startswith("~~~"):  # Alternative Markdown fence occasionally emitted by chat models.
        raw = raw.split("\n", 1)[-1].removesuffix("~~~").strip()
    fence = chr(96) * 3
    if raw.startswith(fence):
        raw = raw.split("\n", 1)[-1].removesuffix(fence).strip()
    obj = json.loads(raw)
    if not isinstance(obj, dict) or set(obj) != {"scope", "outcome", "lessons"}:
        raise ValueError("Unexpected reflection schema")
    if obj["scope"] != scope or obj["outcome"] != evidence["episode"]["outcome"]:
        raise ValueError("Reflection scope or outcome disagrees with the case")
    lessons = obj["lessons"]
    if not isinstance(lessons, list) or not 1 <= len(lessons) <= 3:
        raise ValueError("Reflection must contain one to three lessons")
    refs = _references(scope, evidence)
    for lesson in lessons:
        if not isinstance(lesson, dict) or set(lesson) != {
            "action_class", "assessment", "evidence_ids", "lesson", "next_check"
        }:
            raise ValueError("Unexpected lesson schema")
        ids = lesson["evidence_ids"]
        if (not isinstance(ids, list) or not 1 <= len(ids) <= 3
                or not all(isinstance(ref, str) and ref in refs for ref in ids)
                or any(lesson["action_class"] != refs[ref] for ref in ids)):
            raise ValueError("Action or evidence ID was not observed")
        if lesson["assessment"] not in ("success", "failure", "uncertain"):
            raise ValueError("Unknown lesson assessment")
        if scope == "action" and not evidence.get("events") and lesson["assessment"] != "uncertain":
            raise ValueError("Assessment is inconsistent with the evidence")
        for key in ("lesson", "next_check"):
            sentence = lesson[key]
            if not isinstance(sentence, str) or not 4 <= len(sentence.strip()) <= 320:
                raise ValueError("Lesson or next check is empty or too long")
            # Exclude portable copies of case locations, IDs or paths while allowing
            # ordinary technical vocabulary such as 3D and pi0.5.
            if re.search(r"(?:https?://|/home/|/tmp/|/disk\d|\b(?:task|seed)[-_ ]*\d+"
                         r"|[\[(]\s*-?\d+(?:\.\d+)?\s*,\s*-?\d)", sentence, re.I):
                raise ValueError("Guidance contains literal case coordinates, IDs, or paths")
            lesson[key] = sentence.strip()
    return obj


def generate_reflection(episode_dir, scheme, *, base_url, model=MODEL, timeout_s=120,
                        transport=None, verdict=None):
    """Return one audited reflection. On error no transferable lessons are produced.

    The optional callable transport(url, payload, timeout_s) uses Chat Completions
    request and response dictionaries. The caller persists the returned dictionary.
    """
    start = time.monotonic()
    scopes = {"3": "task", "4": "action", "task": "task", "action": "action",
              "task_rsi": "task", "action_rsi": "action"}
    scope = scopes.get(str(scheme))
    result = {"status": "error", "scope": scope, "verdict": None, "reflection": None,
              "evidence": None, "model": model, "usage": None, "wall_s": None,
              "inference_s": None, "inference_calls": 0, "max_output_tokens": OUTPUT_TOKENS}
    try:
        if scope is None or model != MODEL or not _numeric(timeout_s) or timeout_s <= 0:
            raise ValueError("Unsupported reflection scheme, model, or timeout")
        url = _endpoint(base_url)
        evidence = extract_evidence(episode_dir, scope, verdict=verdict)
        result.update(evidence=evidence, verdict=evidence["episode"]["outcome"])
        payload = {"model": model, "messages": [
            {"role": "system", "content": COMMON + "\n" + PROMPTS[scope]},
            {"role": "user", "content": json.dumps({"scope": scope, "evidence": evidence},
                                                    separators=(",", ":"), allow_nan=False)},
        ], "temperature": 0, "max_tokens": OUTPUT_TOKENS, "stream": False,
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "episode_reflection", "strict": True, "schema": _schema(scope, evidence)}},
            "chat_template_kwargs": {"enable_thinking": False}}
        inference_start = time.monotonic()
        result["inference_calls"] = 1
        try:
            reply = (transport or _local_post)(url, payload, timeout_s)
        finally:
            result["inference_s"] = round(time.monotonic() - inference_start, 4)
        if not isinstance(reply, dict):
            raise ValueError("Expected a Chat Completions response object")
        usage = reply.get("usage")
        if isinstance(usage, dict):
            result["usage"] = {key: usage[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")
                               if type(usage.get(key)) is int and usage[key] >= 0}
        choice = reply["choices"][0]
        if choice.get("finish_reason") == "length":
            raise ValueError("Reflection exceeded the output budget")
        raw = choice["message"]["content"]
        if not isinstance(raw, str) or not 0 < len(raw) <= 10000:
            raise ValueError("Expected bounded, nonempty Qwen response text")
        result["raw_response"] = raw
        result["reflection"] = _validate(raw, scope, evidence)
        result["status"] = "ok"
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OSError,
            RuntimeError, http.client.HTTPException) as exc:
        result["error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
    finally:
        result["wall_s"] = round(time.monotonic() - start, 4)
    return result
