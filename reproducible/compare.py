"""Verify two independent seeded LIBERO rollouts of the same protocol and scene."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re


class IncompleteEvidence(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise IncompleteEvidence(message)


def read_json(path):
    return json.loads(path.read_bytes())


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def first_diff(left, right, path):
    if type(left) is type(right):
        if isinstance(left, dict):
            for key in sorted(left.keys() | right.keys()):
                subpath = f"{path}.{key}"
                if key not in left or key not in right:
                    return {"at": subpath, "missing_in": "left" if key not in left else "right"}
                diff = first_diff(left[key], right[key], subpath)
                if diff:
                    return diff
            return None
        if isinstance(left, list):
            for index, (a, b) in enumerate(zip(left, right)):
                diff = first_diff(a, b, f"{path}[{index}]")
                if diff:
                    return diff
            if len(left) != len(right):
                return {"at": f"{path}[{min(len(left), len(right))}]", "left_count": len(left), "right_count": len(right)}
            return None
        if left == right:
            return None

    def describe(value):
        if len(str(value)) <= 160:
            return value
        raw = json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
        return {"prefix": str(value)[:120], "sha256": hashlib.sha256(raw).hexdigest()}

    return {"at": path, "left": describe(left), "right": describe(right)}


def normalized_configuration(config):
    # Local API ports, vLLM creation times and permissions IDs are transport metadata.
    config = dict(config)
    config.pop("local_endpoint", None)
    if config.get("served_model"):
        model = dict(config["served_model"])
        model.pop("created", None)
        permissions = model.get("permission", [])
        model["permission"] = [{k: v for k, v in item.items() if k not in {"id", "created"}}
                               for item in permissions]
        config["served_model"] = model
    return config


def rgb_digest(path):
    from PIL import Image

    with Image.open(path) as image:
        return {"size": list(image.size), "sha256": hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()}


def qwen_requests(episode, protocol):
    rows = read_rows(episode / "qwen_requests.jsonl")
    counts = {}
    for row in rows:
        role = row["role"]
        counts[role] = counts.get(role, 0) + 1
        require(role in {"planner", "reflection"} and row["index"] == counts[role] and type(row["seed"]) is int,
                f"{episode}: invalid Qwen request index or seed for {role}")
        key = ["rsivla-qwen-v1", protocol["master_seed"], protocol["suite"], protocol["task"],
               protocol["scene_seed"], role, row["index"]]
        encoded = json.dumps(key, ensure_ascii=False, separators=(",", ":")).encode()
        expected = int.from_bytes(hashlib.sha256(encoded).digest()[:4], "big") & 0x7fffffff
        require(row["params"]["seed"] == row["seed"] == expected,
                f"{episode}: Qwen {role} request {row['index']} lacks the protocol seed")
        for key in ("request_sha256", "response_sha256", "settings_sha256", "tools_sha256"):
            require(digest(row[key]), f"{episode}: missing Qwen {key} for {role} request {row['index']}")
        require(bool(row["message_sha256"]) and all(map(digest, row["message_sha256"])),
                f"{episode}: missing Qwen message hashes")
    require(counts.get("planner", 0) > 0, f"{episode}: no audited Qwen planner requests")
    return rows


def direct_trace(episode, steps, score):
    rows = read_rows(episode / "actions.jsonl")
    require(len(rows) == len(steps) - 1 == score["policy_chunks"], f"{episode}: incomplete direct policy chunks")
    next_step = 1
    first_terminal = None
    for row, step in zip(rows, steps[1:]):
        actions, term, trunc = row["actions"], row["terminated"], row["truncated"]
        size = len(actions)
        require(row["start_step"] == next_step and size > 0 and len(term) == len(trunc) == size
                and step["command"] == {"action": "pi05_action_chunk", "size": size},
                f"{episode}: incomplete direct action batch at simulation step {next_step}")
        require(all(len(a) == 7 and all(type(x) in (int, float) and math.isfinite(x) for x in a) for a in actions)
                and all(type(flag) is bool for flag in [*term, *trunc]),
                f"{episode}: malformed direct action or flag at simulation step {next_step}")
        for i, (done, limited) in enumerate(zip(term, trunc)):
            if first_terminal is None and (done or limited):
                first_terminal = next_step + i
        next_step += size
        require(step["sim_step"] == next_step - 1 and step["terminated"] == any(term)
                and step["truncated"] == any(trunc), f"{episode}: inconsistent direct simulation step {next_step - 1}")
    require(score["sim_steps"] == next_step - 1 and first_terminal == score["first_native_terminal_sim_step"],
            f"{episode}: inconsistent direct horizon or first terminal step")
    return rows


def planner_transcript(episode, journal):
    paths = list(episode.glob("transcript_*.json"))
    require(len(paths) == 1, f"{episode}: missing or ambiguous planner transcript")
    log = (episode / "run.log").read_text(errors="replace")
    # Native success can occur before a planner timeout; verify_episode then
    # returns early and never copies the late timeout into the score.
    require(not re.search(r"^\S+ \S+ E \[(?:agent|api_loop)\].*API planner timed out after [\d.]+s",
                          log, re.MULTILINE), f"{episode}: planner watchdog interrupted this trajectory")
    transcript = read_json(paths[0])
    planner_count = sum(row["role"] == "planner" for row in journal)
    stats = transcript["stats"]
    require(stats.get("requests") == planner_count, f"{episode}: planner requests disagree with finalized transcript")
    assistant = [m for m in transcript["messages"] if m["role"] == "assistant"]
    blocks = [b for m in assistant for b in m["content"] if b["type"] == "tool_use"]
    require(len(assistant) == planner_count and len(blocks) == stats["tool_calls"],
            f"{episode}: incomplete planner decisions or tool calls")
    return transcript["messages"][0]["content"], sum(b["name"] == "segment" for b in blocks)


def episode_evidence(root):
    protocol = read_json(root / "protocol.json")
    run_id = read_json(root / "run.json")["run_id"]
    require(protocol and isinstance(run_id, str) and run_id.strip(), f"{root}: missing protocol or run ID")
    episode = root / "episode"
    config = read_json(episode / "configuration.json")
    score = read_json(episode / "summary.json")
    steps = read_json(episode / "states.json")["steps"]
    require(steps and score["verdict"] in {"success", "failure"}, f"{episode}: no scored rollout")
    arm = protocol["arm"]
    require(arm in {1, 2, 3, 4, 5} and config["planner"] == ("pi05" if arm == 1 else "qwen")
            and (config["suite"], config["task"], config["seed"]) ==
            (protocol["suite"], protocol["task"], protocol["scene_seed"]), f"{episode}: scene or arm mismatch")
    require(not (episode / "infrastructure_error.json").exists() and not score.get("runner_error")
            and "time budget" not in score.get("reason", ""), f"{episode}: incomplete or timed-out rollout")
    require(steps[0]["step_idx"] == 0, f"{episode}: missing initial state")
    initial_frame = rgb_digest(episode / "agentview_policy.png" / "00.png")
    require(initial_frame["sha256"] == score["initial_rgb_sha256"],
            f"{episode}: initial RGB does not match native score")
    if "initial_rgb_size" in score:
        require(initial_frame["size"] == score["initial_rgb_size"], f"{episode}: mismatched initial RGB size")
    historical = protocol.get("historical_initial_rgb")
    require(not historical or historical == initial_frame["sha256"], f"{episode}: unexpected historical scene")

    native = score["native"]
    language = steps[0]["extras"]["task_language"]
    require(isinstance(language, str) and language.strip() and native["task_language"] == language,
            f"{episode}: missing or inconsistent native task goal")
    final = next((s for s in steps if s["terminated"] or s["truncated"]), steps[-1])
    for key in ("step_idx", "terminated", "truncated"):
        require(native[key] == final[key], f"{episode}: final native {key} not reflected in summary")
    require((score["verdict"] == "success") == bool(final["terminated"]),
            f"{episode}: native termination inconsistent with verdict")

    evidence = {
        "protocol": protocol,
        "configuration": normalized_configuration(config),
        "initial": {"task": language, "frame": initial_frame, "state": steps[0].get("state")},
    }
    if config["planner"] == "qwen":
        evidence["qwen_requests"] = qwen_requests(episode, protocol)
        first_message, segment_attempts = planner_transcript(episode, evidence["qwen_requests"])
        separator = ("\n\nPrior reflections from this evaluation arm\n"
                     "Use relevant lessons and check their assumptions against current observations.\n\n")
        memory = first_message.partition(separator)[2]
        memory_sha = hashlib.sha256(memory.encode()).hexdigest()
        if arm in {3, 4}:
            require(memory_sha == protocol["memory_sha256"], f"{episode}: first Qwen prompt uses a different RSI memory")
    else:
        evidence["direct_actions"] = direct_trace(episode, steps, score)
        segment_attempts = 0

    runtime = episode / "runtime"
    for role in ("sim", "sim_worker", "pi05", "sam3"):
        seed_file = runtime / f"{role}.seed.json"
        if role in {"sim", "sim_worker"} or seed_file.exists():
            seed = read_json(seed_file)
            require(seed["role"] == role and type(seed["seed"]) is int and seed["deterministic_algorithms"] is True,
                    f"{seed_file}: invalid runtime role, seed or deterministic setting")
            evidence[f"{role}_seed"] = seed
        calls = runtime / f"{role}.calls.jsonl"
        if calls.exists():
            rows = read_rows(calls)
            require(not rows or seed_file.is_file(), f"{calls}: missing corresponding seed")
            for index, row in enumerate(rows):
                require(row["index"] == index and digest(row["input_sha256"]) and digest(row["output_sha256"]),
                        f"{calls}: invalid inference log record {index}")
            evidence[f"{role}_calls"] = rows

    native_steps = []
    for idx, step in enumerate(steps):
        require(step["step_idx"] == idx, f"{episode}: missing native step {idx}")
        # Elapsed wall time is retained in raw evidence; the model-visible
        # version, including any timing information, is checked on the wire.
        step = {k: v for k, v in step.items() if k != "elapsed_s"}
        if "agentview_policy.png" in step.get("artifacts", []):
            step["policy_rgb"] = rgb_digest(episode / "agentview_policy.png" / f"{idx:02}.png")
        native_steps.append(step)
    evidence["native_steps"] = native_steps
    if arm == 1:
        chunks = len(evidence["direct_actions"])
    else:
        primitives = [s.get("result", {}).get("chunks_used") for s in steps
                      if s.get("command", {}).get("action") in {"pi0_pick", "pi0_doubled"}]
        require(all(type(n) is int and n >= 0 for n in primitives), f"{episode}: incomplete VLA primitive")
        chunks = sum(primitives)
    require(len(evidence.get("pi05_calls", [])) == chunks, f"{runtime}: expected {chunks} π0.5 predictions")
    # Both found and not-found SAM responses write one segment_NN.json. An
    # invalid argument can fail before RPC; a service response may fail decoding.
    segments = sum(bool(re.fullmatch(r"segment_\d+\.json", n))
                   for s in steps for n in s.get("artifacts", []))
    require(segments <= len(evidence.get("sam3_calls", [])) <= segment_attempts,
            f"{runtime}: SAM3 calls disagree with tool attempts and saved segmentation results")

    for gate in (episode / "gate_events.jsonl", root / "gate_events.jsonl"):
        if gate.exists():
            evidence["gate"] = read_rows(gate)
            break
    if arm == 5:
        rows = evidence.get("gate") or []
        require(rows and rows[0]["event"] == "init" and rows[0]["action_sha256"] == memory_sha,
                f"{episode}: scheme 5 gate initialization or action memory mismatch")
    evidence["outcome"] = {"verdict": score["verdict"], "native": native, "reason": score.get("reason")}
    return run_id, evidence


def compare(left, right):
    roots = [p.parent if p.name == "episode" else p for p in (Path(left), Path(right))]
    require(roots[0].resolve() != roots[1].resolve(), "independent run directories are required")
    a_id, a = episode_evidence(roots[0])
    b_id, b = episode_evidence(roots[1])
    require(a_id != b_id, "runs have the same execution ID")
    differences = {}
    for layer in dict.fromkeys([*a, *b]):
        if layer not in a or layer not in b:
            differences[layer] = {"at": layer, "missing_in": "left" if layer not in a else "right"}
        else:
            diff = first_diff(a[layer], b[layer], layer)
            if diff:
                differences[layer] = diff
    return {"status": "different" if differences else "match", "run_ids": [a_id, b_id],
            "roots": [str(p.resolve()) for p in roots], "verdicts": [a["outcome"]["verdict"], b["outcome"]["verdict"]],
            "qwen_request_counts": [len(z.get("qwen_requests", [])) for z in (a, b)],
            "native_action_counts": [len(z["native_steps"]) - 1 for z in (a, b)],
            "first_difference_by_layer": differences}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = compare(args.left, args.right)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ImportError) as exc:
        report = {"status": "incomplete", "reason": str(exc)}
    report["verifier_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(rendered + "\n")
    print(rendered)
    return {"match": 0, "different": 1, "incomplete": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
