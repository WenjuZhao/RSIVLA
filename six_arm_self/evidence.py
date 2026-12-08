"""Independent validation of the seeded arm-six rollout against native and model records."""

import hashlib
import re
from reproducible.compare import (
    read_json,
    require,
    rgb_digest,
    normalized_configuration,
    qwen_requests,
    planner_transcript,
    read_rows,
    digest,
)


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
    require(
        arm == 6
        and config["planner"] == "qwen"
        and (config["suite"], config["task"], config["seed"])
        == (protocol["suite"], protocol["task"], protocol["scene_seed"]),
        f"{episode}: scene or arm mismatch",
    )
    require(
        not (episode / "infrastructure_error.json").exists()
        and not score.get("runner_error")
        and "time budget" not in score.get("reason", ""),
        f"{episode}: incomplete or timed-out rollout",
    )
    require(steps[0]["step_idx"] == 0, f"{episode}: missing initial state")
    initial_frame = rgb_digest(episode / "agentview_policy.png" / "00.png")
    require(
        initial_frame["sha256"] == score["initial_rgb_sha256"],
        f"{episode}: initial RGB does not match native score",
    )
    if "initial_rgb_size" in score:
        require(initial_frame["size"] == score["initial_rgb_size"], f"{episode}: mismatched initial RGB size")
    historical = protocol.get("historical_initial_rgb")
    require(
        not historical or historical == initial_frame["sha256"], f"{episode}: unexpected historical scene"
    )

    native = score["native"]
    language = steps[0]["extras"]["task_language"]
    require(
        isinstance(language, str) and language.strip() and native["task_language"] == language,
        f"{episode}: missing or inconsistent native task goal",
    )
    final = next((s for s in steps if s["terminated"] or s["truncated"]), steps[-1])
    for key in ("step_idx", "terminated", "truncated"):
        require(native[key] == final[key], f"{episode}: final native {key} not reflected in summary")
    require(
        (score["verdict"] == "success") == bool(final["terminated"]),
        f"{episode}: native termination inconsistent with verdict",
    )

    evidence = {
        "protocol": protocol,
        "configuration": normalized_configuration(config),
        "initial": {"task": language, "frame": initial_frame, "state": steps[0].get("state")},
    }
    evidence["qwen_requests"] = qwen_requests(episode, protocol)
    first_message, segment_attempts = planner_transcript(episode, evidence["qwen_requests"])
    separator = (
        "\n\nPrior reflections from this evaluation arm\n"
        "Use relevant lessons and check their assumptions against current observations.\n\n"
    )
    memory_sha = hashlib.sha256(first_message.partition(separator)[2].encode()).hexdigest()

    runtime = episode / "runtime"
    for role in ("sim", "sim_worker", "pi05", "sam3"):
        seed_file = runtime / f"{role}.seed.json"
        if role in {"sim", "sim_worker"} or seed_file.exists():
            seed = read_json(seed_file)
            require(
                seed["role"] == role
                and type(seed["seed"]) is int
                and seed["deterministic_algorithms"] is True,
                f"{seed_file}: invalid runtime role, seed or deterministic setting",
            )
            evidence[f"{role}_seed"] = seed
        calls = runtime / f"{role}.calls.jsonl"
        if calls.exists():
            rows = read_rows(calls)
            require(not rows or seed_file.is_file(), f"{calls}: missing corresponding seed")
            for index, row in enumerate(rows):
                require(
                    row["index"] == index and digest(row["input_sha256"]) and digest(row["output_sha256"]),
                    f"{calls}: invalid inference log record {index}",
                )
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
    primitives = [
        s.get("result", {}).get("chunks_used")
        for s in steps
        if s.get("command", {}).get("action") in {"pi0_pick", "pi0_doubled"}
    ]
    require(all(type(n) is int and n >= 0 for n in primitives), f"{episode}: incomplete VLA primitive")
    chunks = sum(primitives)
    require(len(evidence.get("pi05_calls", [])) == chunks, f"{runtime}: expected {chunks} π0.5 predictions")
    # Both found and not-found SAM responses write one segment_NN.json. An
    # invalid argument can fail before RPC; a service response may fail decoding.
    segments = sum(bool(re.fullmatch(r"segment_\d+\.json", n)) for s in steps for n in s.get("artifacts", []))
    require(
        segments <= len(evidence.get("sam3_calls", [])) <= segment_attempts,
        f"{runtime}: SAM3 calls disagree with tool attempts and saved segmentation results",
    )

    for gate in (episode / "gate_events.jsonl", root / "gate_events.jsonl"):
        if gate.exists():
            evidence["gate"] = read_rows(gate)
            break
    rows = evidence.get("gate") or []
    require(
        rows and rows[0]["event"] == "init" and rows[0]["action_sha256"] == memory_sha,
        f"{episode}: scheme 6 gate initialization or action memory mismatch",
    )
    evidence["outcome"] = {"verdict": score["verdict"], "native": native, "reason": score.get("reason")}
    return run_id, evidence
