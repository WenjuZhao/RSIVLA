"""Verify independent seeded Qwen rollouts through the first native task success."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "reproducible"), str(HERE.parent / "Harness VLA")]
from reproducible import compare as strict
from qwen_terminal.run_native import native_manifest
from rsi_eval import reflection
from speedup.verify import adapter_manifest, archive_runs, elapsed


def protocol_without_adapters(protocol, candidate):
    runtimes = dict(protocol["runtimes"])
    if candidate:
        strict.require(runtimes.pop("native_stop", None) == native_manifest(), "Unknown native-stop adapter")
    else:
        strict.require("native_stop" not in runtimes, "Reference already uses native stopping")
    adapter = runtimes.pop("performance_adapter", None)
    if adapter is not None:
        strict.require(adapter == adapter_manifest(adapter["loader"] == "cpu_snapshot"),
                       "Unknown performance adapter")
    return {**protocol, "runtimes": runtimes}


def read_transcript(root, evidence):
    episode = root / "episode"
    score = strict.read_json(episode / "summary.json")
    path, = episode.glob("transcript_*.json")
    transcript = strict.read_json(path)
    config = evidence["configuration"]
    strict.require(score["transcript_file"] == path.name and
                   all(transcript[k] == config[k] == score["task"][k] for k in ("suite", "task", "seed", "model"))
                   and transcript["finish"] == score["planner"]["finish"],
                   f"{root}: transcript and score disagree")
    strict.require(all(row["role"] == "planner" for row in evidence["qwen_requests"]),
                   f"{root}: expected a frozen-memory planner-only rollout")
    protocol = evidence["protocol"]
    for role in ("sim", "sim_worker", "pi05", "sam3"):
        if role + "_seed" in evidence:
            key = ["rsivla-physics-v1", protocol["master_seed"], protocol["suite"], protocol["task"],
                   protocol["scene_seed"], role]
            raw = json.dumps(key, separators=(",", ":")).encode()
            expected = int.from_bytes(hashlib.sha256(raw).digest()[:4], "big")
            strict.require(evidence[role + "_seed"]["seed"] == expected, f"{root}: incorrect {role} seed")
    return transcript


def server_evidence(root, data):
    raw = (root / "episode/qwen_server.log").read_bytes()
    starts = re.findall(rb"Started server process \[(\d+)\]", raw)
    strict.require(data["configuration"].get("qwen_server_owner") == "launcher" and len(starts) == 1,
                   f"{root}: missing a fresh local Qwen server startup")
    replies = re.findall(rb'\(APIServer pid=(\d+)\).*?"POST /v1/chat/completions HTTP/[\d.]+" 200 OK', raw)
    strict.require(len(replies) == len(data["qwen_requests"]) and set(replies) == set(starts),
                   f"{root}: live server replies do not account for the Qwen request journal")
    return {"pid": int(starts[0]), "completed_requests": len(replies), "log_sha256": hashlib.sha256(raw).hexdigest()}


def terminal_boundary(steps, messages):
    """Find the reference boundary from the first absorbing state and its matching real tool reply."""
    state = next((s for s in steps if s["terminated"] or s["truncated"]), None)
    strict.require(state and state["step_idx"] > 0 and state["terminated"] is True and state["truncated"] is False,
                   "No eligible first native success")
    command, step = state["command"], state["step_idx"]
    request = 0
    calls = []
    for i, msg in enumerate(messages):
        if msg["role"] == "assistant":
            request += 1
            calls = [b for b in msg["content"] if b["type"] == "tool_use"]
        if msg["role"] != "tool" or msg.get("name") != command["action"]:
            continue
        try:
            raw = json.loads(msg["content"])
        except (TypeError, ValueError):
            continue
        if not isinstance(raw, dict) or raw.get("step") != step or raw.get("terminated") is not True:
            continue
        strict.require(len(calls) == 1 and calls[0]["name"] == command["action"] and
                       calls[0]["id"] == msg["tool_call_id"] == f"call_{request}_0_0"
                       and messages[i - 1]["role"] == "assistant" and
                       type(raw["step"]) is int and raw.get("truncated") is False and not raw.get("error") and
                       raw.get("log", {}).get("command") == command and raw["log"].get("result") == state["result"]
                       and not state["result"].get("error") and raw.get("state") == state["state"] and
                       raw.get("task_language") == state["extras"]["task_language"],
                       f"Terminal tool return conflicts with native state or planner turn at step {step}")
        return {"source": "host_native_termination", "status": "success", "step": step,
                "tool": command["action"], "tool_call_id": msg["tool_call_id"], "request": request}, i + 1
    raise strict.IncompleteEvidence(f"Missing terminal tool result for step {step}")


def camera_evidence(root, steps):
    episode = root / "episode"
    frames = {}
    for step in (steps[0], steps[-1]):
        index = step["step_idx"]
        images = {n for n in step["artifacts"] if n.endswith(".png") and n.startswith(("agentview", "wrist"))}
        strict.require({"agentview_policy.png", "agentview.png", "wrist.png"} <= images,
                       f"{root}: native RGB evidence missing at step {index}")
        frames[index] = {name: strict.rgb_digest(episode / name / f"{index:02d}.png") for name in sorted(images)}
    return frames


def prefix_evidence(evidence, transcript, marker, end):
    data = dict(evidence)
    steps = data["native_steps"][:marker["step"] + 1]
    data["native_steps"] = steps
    data["qwen_requests"] = data["qwen_requests"][:marker["request"]]
    messages = transcript["messages"]
    data["transcript_messages"] = messages[:end]
    chunks = sum(s["result"]["chunks_used"] for s in steps
                 if s.get("command", {}).get("action") in {"pi0_pick", "pi0_doubled"})
    data["pi05_calls"] = data.get("pi05_calls", [])[:chunks]
    # The SAM service only records RPCs that reached inference. If a suffix
    # contains SAM attempts, use an exact split only when the counts identify it.
    def sam_attempts(part):
        return sum(b["name"] == "segment" for m in part if m["role"] == "assistant"
                   for b in m["content"] if b["type"] == "tool_use")

    sam_calls = data.get("sam3_calls", [])
    total = len(sam_calls)
    lower = max(0, total - sam_attempts(messages[end:]))
    upper = min(total, sam_attempts(messages[:end]))
    strict.require(lower == upper, "Cannot assign each SAM3 inference to the correct side of native success")
    data["sam3_calls"] = sam_calls[:upper]
    for role in ("pi05", "sam3"):
        if not data[role + "_calls"]:
            data.pop(role + "_seed", None)
    # Gate interventions record the native step that triggered them.
    if "gate" in data:
        gate = []
        for row in data["gate"]:
            if row["event"] == "init":
                gate.append(row)
                continue
            details = row["evidence"]
            indices = details.get("consecutive_steps") or [g[0] for g in details["grasp_steps_lifts_targets"]]
            if max(indices) <= marker["step"]:
                gate.append(row)
        data["gate"] = gate
    return data


def reflection_inputs(root, verdict):
    result = {}
    for scope in ("task", "action"):
        item = reflection.extract_evidence(root / "episode", scope, verdict=verdict)
        episode = item["episode"]
        strict.require(episode.get("log_coverage") in ("through_first_native_terminal", "full_nonterminal_episode")
                       and episode.get("turns_used", 0) > 0 and "tool_calls" in episode,
                       f"{root}: incomplete {scope} reflection evidence")
        result[scope] = item
    return result


def compare_runs(reference, variant):
    reference, variant = Path(reference).resolve(), Path(variant).resolve()
    strict.require(reference != variant, "Independent run directories are required")
    run_ids, evidence, transcripts, servers = [], [], [], []
    for root, candidate in ((reference, False), (variant, True)):
        run_id, data = strict.episode_evidence(root)
        strict.require(data["protocol"]["arm"] in (2, 3, 4, 5), "A seeded Qwen run is required")
        transcripts.append(read_transcript(root, data))
        servers.append(server_evidence(root, data))
        data["protocol"] = protocol_without_adapters(data["protocol"], candidate)
        run_ids.append(run_id)
        evidence.append(data)
    strict.require(run_ids[0] != run_ids[1], "Same execution ID in both archives")
    strict.require(servers[0]["log_sha256"] != servers[1]["log_sha256"], "Identical Qwen server logs in both archives")
    requests = [len(d["qwen_requests"]) for d in evidence]
    native_steps = [len(d["native_steps"]) - 1 for d in evidence]
    finish = transcripts[1]["finish"]
    marker = None
    scope = "complete_rollout"
    if isinstance(finish, dict) and finish.get("source") == "host_native_termination":
        scope = "through_first_native_success_inclusive"
        for i, (data, transcript) in enumerate(zip(evidence, transcripts)):
            marker, end = terminal_boundary(data["native_steps"], transcript["messages"])
            strict.require(data["outcome"]["verdict"] == "success" and
                           data["outcome"]["native"]["step_idx"] == marker["step"], "Native verdict mismatch")
            if i == 1:
                strict.require(not strict.first_diff(marker, finish, "finish") and end == len(transcript["messages"])
                               and marker["request"] == requests[1] and marker["step"] == native_steps[1],
                               "Host marker or candidate length disagrees with the actual terminal turn")
            evidence[i] = prefix_evidence(data, transcript, marker, end)
            evidence[i]["terminal_marker"] = marker
    else:
        for data, transcript in zip(evidence, transcripts):
            data["transcript"] = {k: v for k, v in transcript.items() if k != "elapsed_s"}
            for role in ("pi05", "sam3"):
                data.setdefault(role + "_calls", [])
    for root, data in zip((reference, variant), evidence):
        data["camera_rgb"] = camera_evidence(root, data["native_steps"])
        data["reflection_inputs"] = reflection_inputs(root, data["outcome"]["verdict"])
    differences = {}
    left, right = evidence
    for layer in sorted(left.keys() | right.keys()):
        diff = strict.first_diff(left.get(layer), right.get(layer), layer)
        if diff:
            differences[layer] = diff
    reflection_report = {}
    for name in ("task", "action"):
        inputs = [d["reflection_inputs"][name] for d in evidence]
        reflection_report[name] = {
            "match": strict.first_diff(*inputs, name) is None,
            "sha256": [hashlib.sha256(json.dumps(v, sort_keys=True, ensure_ascii=False,
                                                 separators=(",", ":")).encode()).hexdigest() for v in inputs],
        }
    return {"status": "different" if differences else "match", "scope": scope, "run_ids": run_ids,
            "qwen_servers": servers,
            "reflection_inputs": reflection_report, "generated_memories_compared": False,
            "verdicts": [d["outcome"]["verdict"] for d in evidence],
            "native_action_counts": native_steps, "qwen_request_counts": requests,
            "compared_qwen_requests": [len(d["qwen_requests"]) for d in evidence],
            "terminal_marker": marker, "first_difference_by_layer": differences}


def runs(path):
    path = path.resolve()
    if path.name == "episode":
        path = path.parent
    if (path / "run.json").is_file():
        return [path]
    all_runs = archive_runs(path)
    protocol = strict.read_json(path / "protocol.json")
    strict.require(all(strict.read_json(r / "protocol.json") == protocol for r in all_runs),
                   f"{path}: inconsistent group protocol")
    return all_runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("variant", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        reference, candidates = runs(args.reference), runs(args.variant)
        all_runs = reference + candidates
        strict.require(len({strict.read_json(r / "run.json")["run_id"] for r in all_runs}) == len(all_runs),
                       "Each archive must have an independent execution ID")
        comparisons = [compare_runs(reference[0], c) for c in candidates]
        report = {"status": "match" if all(c["status"] == "match" for c in comparisons) else "different",
                  "reference": str(reference[0]), "variants": list(map(str, candidates)), "comparisons": comparisons,
                  "timing": {"scope": "run start to finalized episode summary, including service startup",
                             "reference_seconds": round(elapsed(reference[0]), 3),
                             "candidate_seconds": [round(elapsed(c), 3) for c in candidates]}}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, ImportError) as exc:
        report = {"status": "incomplete", "reason": str(exc)}
    report["verifier_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n")
    print(rendered)
    return {"match": 0, "different": 1, "incomplete": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
