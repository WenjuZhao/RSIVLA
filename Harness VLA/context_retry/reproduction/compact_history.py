"""Bound the request history for one local Qwen planning episode."""

import json
from dataclasses import replace

from pydantic_ai.messages import (
    BinaryContent, ModelRequest, ModelResponse, SystemPromptPart, TextPart,
    ToolCallPart, ToolReturnPart, UserPromptPart,
)


RECENT_TURNS = 5
IMAGE_LIMIT = 4
SUMMARY_HEADER = "[Earlier episode tool observations]\n"
OMITTED_IMAGE = "[Earlier image omitted; use read_image with its step to revisit it.]"


def _text(value):
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _clip(text, limit):
    if len(text) <= limit:
        return text
    marker = "\n[… excerpt …]\n"
    available = limit - len(marker)
    tail = available // 3
    return text[:available - tail] + marker + text[-tail:]


def _object(value):
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.lstrip().startswith("{"):
        try:
            obj = json.loads(value)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    return {}


def _observation(value):
    """Keep grounded coordinates, robot status, and execution results in older turns."""
    obj = _object(value)
    keys = ("path", "size", "step", "terminated", "truncated", "found", "world_xyz",
            "score", "segment_artifact", "world_error", "error", "status", "success")
    result = {key: obj[key] for key in keys if key in obj}
    state = obj.get("state")
    if isinstance(state, dict):
        for key in ("robot0_eef_pos", "robot0_gripper_qpos"):
            if key in state:
                result[key] = state[key]
    log = obj.get("log")
    if isinstance(log, dict) and "result" in log:
        result["result"] = _clip(_text(log["result"]), 350)
    return _text(result) if result else _text(value)


def _tool_value(part, newest):
    value = part.content
    if part.tool_name == "read_text_file":
        obj = _object(value)
        if isinstance(obj.get("content"), str):
            # A freshly requested reference remains readable in the next decision.
            # On later turns retain its path, section titles and a short excerpt.
            body = obj["content"]
            limit = 35000 if newest else 1500
            if len(body) <= limit:
                return part
            compact = {key: obj[key] for key in ("path", "size") if key in obj}
            if not newest:
                headings = [line[:140] for line in body.splitlines() if line.startswith("#")]
                compact["sections"] = _clip("\n".join(headings), 480)
            compact["content"] = _clip(body, limit)
            return replace(part, content=_text(compact))
    limit = 7000 if newest else 2400
    if len(_text(value)) <= limit:
        return part
    concise = _observation(value)
    return replace(part, content=_clip(concise, limit))


def _call(part):
    if len(_text(part.args)) <= 2200:
        return part
    # Keep the tool name, argument names, and call ID. A large report body in a
    # completed write should not be resent in full on every later request.
    args = _object(part.args)
    if args:
        compact = {k: v if len(_text(v)) <= 240 else _clip(_text(v), 240)
                   for k, v in list(args.items())[:16]}
    else:
        compact = {"historical_args": _clip(_text(part.args), 700)}
    return replace(part, args=compact)


def _record(group):
    calls = {p.tool_call_id: p for m in group for p in m.parts if isinstance(p, ToolCallPart)}
    lines = []
    for message in group:
        for part in message.parts:
            if isinstance(part, ToolReturnPart):
                call = calls.get(part.tool_call_id)
                args = _clip(_text(call.args), 150) if call else ""
                result = _clip(_observation(part.content), 420)
                lines.append(f"{part.tool_name}({args}): {result}")
            elif getattr(part, "part_kind", "") in ("retry-prompt", "retry-feedback"):
                lines.append("Retry: " + _clip(_text(part.content), 400))
    return [" ".join(line.splitlines()) for line in lines]


def compact_history(messages):
    """Preserve complete tool exchanges while bounding text and image history."""
    if not messages or not isinstance(messages[0], ModelRequest):
        return list(messages)
    prefix, groups = [], []
    for message in messages:
        if isinstance(message, ModelResponse):
            groups.append([])
        (groups[-1] if groups else prefix).append(message)
    if not groups:
        return list(messages)

    # Select the newest image entries across turns, even when several text-only
    # turns have elapsed since the last camera observation.
    images = []
    latest_state = None
    latest_retry = None
    for i, group in enumerate(groups):
        for j, message in enumerate(group):
            for k, part in enumerate(message.parts):
                if (getattr(part, "part_kind", "") in ("retry-prompt", "retry-feedback")
                        or getattr(part, "outcome", None) == "retried"):
                    latest_retry = i
                if isinstance(part, ToolReturnPart) and "state" in _object(part.content):
                    latest_state = i
                if isinstance(part, UserPromptPart) and isinstance(part.content, (list, tuple)):
                    for n, item in enumerate(part.content):
                        if isinstance(item, BinaryContent) and item.media_type.startswith("image/"):
                            images.append((i, j, k, n))
    kept_images = set(images[-IMAGE_LIMIT:])
    keep = set(range(max(0, len(groups) - RECENT_TURNS), len(groups)))
    keep.update(key[0] for key in kept_images)
    if latest_state is not None:
        keep.add(latest_state)
    if latest_retry is not None:
        keep.add(latest_retry)

    # Carry the existing compact summary forward. ProcessHistory may present
    # its previous output, or the full history, on the next call.
    first_parts, summary = [], []
    for part in prefix[0].parts:
        if (isinstance(part, UserPromptPart) and isinstance(part.content, str)
                and part.content.startswith(SUMMARY_HEADER)):
            summary.extend(part.content[len(SUMMARY_HEADER):].splitlines())
        else:
            first_parts.append(part)

    result = list(prefix)
    for i, group in enumerate(groups):
        if i not in keep:
            summary.extend(_record(group))
            # Dynamic system prompts, if present, keep their original roles.
            for message in group:
                first_parts.extend(p for p in message.parts if isinstance(p, SystemPromptPart))
            continue
        for j, message in enumerate(group):
            parts = []
            for k, part in enumerate(message.parts):
                if isinstance(part, ToolReturnPart):
                    part = _tool_value(part, newest=i == len(groups) - 1)
                elif isinstance(part, ToolCallPart):
                    part = _call(part)
                elif isinstance(part, TextPart) and len(part.content) > 1800:
                    part = replace(part, content=_clip(part.content, 1800), id=None)
                elif getattr(part, "part_kind", "") in ("retry-prompt", "retry-feedback"):
                    if len(_text(part.content)) > 2000:
                        part = replace(part, content=_clip(_text(part.content), 2000))
                elif isinstance(part, UserPromptPart) and isinstance(part.content, (list, tuple)):
                    content = [
                        OMITTED_IMAGE if (isinstance(item, BinaryContent)
                                          and item.media_type.startswith("image/")
                                          and (i, j, k, n) not in kept_images) else item
                        for n, item in enumerate(part.content)
                    ]
                    part = replace(part, content=content)
                parts.append(part)
            result.append(replace(message, parts=parts))
    if summary:
        first_parts.append(UserPromptPart(content=SUMMARY_HEADER + "\n".join(summary[-16:]),
                                          timestamp=result[0].timestamp))
    result[0] = replace(result[0], parts=first_parts)
    return result
