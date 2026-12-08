"""Generate and authenticate the two fusion reflections from one scored episode."""

import hashlib
import json
from pathlib import Path

from four_arm.episode import scored_verdict
from reproducible import compare, qwen_seed
from rsi_eval import memory, reflection

SCOPES = ("task", "action")


def write_json(path, data):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def reflect_on_rollout(episode, endpoint, master_seed):
    verdict = scored_verdict(episode)
    if verdict is None:
        return
    config = compare.read_json(episode / "configuration.json")
    sequence = qwen_seed.ChatSequence(
        base_seed=master_seed,
        suite=config["suite"],
        task=config["task"],
        scene_seed=config["seed"],
        journal=episode / "qwen_requests.jsonl",
        role="reflection",
    )
    for scope in SCOPES:

        def send(url, payload, timeout):
            index = sequence.index
            request = sequence.prepare(payload)
            response = sequence.complete(request, reflection._local_post(url, request, timeout))
            decisions = [
                {"message": c["message"], "finish_reason": c["finish_reason"]} for c in response["choices"]
            ]
            wire = {"index": index, "request": request, "decisions": decisions}
            write_json(episode / f"reflection_{scope}_wire.json", wire)
            return response

        report = reflection.generate_reflection(
            episode, scope, base_url=endpoint, verdict=verdict, transport=send
        )
        write_json(episode / f"reflection_{scope}.json", report)
        print(f"Fusion {scope} reflection: {report['status']}", flush=True)


def verified_lesson(cell, outcome, scope, episode, report):
    protocol = compare.read_json(episode.parent / "protocol.json")
    if (cell.arm, protocol["arm"], protocol["suite"], protocol["task"], protocol["scene_seed"]) != (
        5,
        5,
        cell.suite,
        cell.task,
        cell.seed,
    ):
        raise ValueError("The reflection must belong to this fusion scene")
    journal = compare.qwen_requests(episode, protocol)
    audited = [r for r in journal if r["role"] == "reflection"]
    prompt_digest = {
        qwen_seed._hash({"role": "system", "content": reflection.COMMON + "\n" + reflection.PROMPTS[s]}): s
        for s in SCOPES
    }
    order = [prompt_digest[row["message_sha256"][0]] for row in audited]
    if order != [s for s in SCOPES if s in order] or journal[-len(audited) :] != audited:
        raise ValueError("The two reviews must follow planning in task then action order")
    index = order.index(scope) + 1
    row = audited[index - 1]
    wire = compare.read_json(episode / f"reflection_{scope}_wire.json")
    request, decisions = wire["request"], wire["decisions"]
    if (
        wire["index"] != index
        or request["seed"] != row["seed"]
        or row["request_sha256"] != qwen_seed._hash(request)
        or row["response_sha256"] != qwen_seed._hash(decisions)
        or len(decisions) != 1
        or decisions[0]["message"]["content"] != report["raw_response"]
    ):
        raise ValueError("Fusion reviewer wire differs from its independently seeded journal")

    sequence = qwen_seed.ChatSequence(
        base_seed=protocol["master_seed"],
        suite=cell.suite,
        task=cell.task,
        scene_seed=cell.seed,
        journal=episode / "qwen_requests.jsonl",
        role="reflection",
    )
    sequence.index = index

    def recorded_reply(url, payload, timeout):
        # Rebuild the exact sampler, prompts, native evidence, and JSON schema without a model call.
        if qwen_seed._hash(sequence.prepare(payload)) != row["request_sha256"]:
            raise ValueError("The recorded request did not review this episode's native trajectory")
        return {"choices": decisions}

    reconstructed = reflection.generate_reflection(
        episode, scope, base_url="http://127.0.0.1:1/v1", verdict=outcome["verdict"], transport=recorded_reply
    )
    fields = ("scope", "verdict", "model", "evidence", "raw_response", "reflection", "inference_calls")
    if reconstructed["status"] != "ok" or any(report[key] != reconstructed[key] for key in fields):
        raise ValueError("The saved reflection does not match the authenticated review of this episode")
    details = {
        "index": index,
        "seed": row["seed"],
        "request_sha256": row["request_sha256"],
        "response_sha256": row["response_sha256"],
    }
    return json.loads(memory.build_memory([report], scope)), details


def validated_lesson(cell, outcome, scope):
    """Return the highest ranked verified lesson and its provenance for this scope."""
    if scope not in SCOPES:
        raise ValueError(f"Unknown fusion review scope {scope}")
    if outcome["verdict"] not in ("success", "failure"):
        return None, {"status": "skipped", "reason": outcome.get("reason", "inconclusive")}
    episode = Path(outcome["archive"]) / "run-1/episode"
    path = episode / f"reflection_{scope}.json"
    if not path.is_file():
        return None, {"status": "missing"}
    raw = path.read_bytes()
    details = {"reflection_sha256": hashlib.sha256(raw).hexdigest()}
    try:
        report = json.loads(raw)
        if report["status"] == "error":
            return None, {**details, "status": "error", "reason": report.get("error", "reflection_failed")}
        if report["status"] != "ok":
            raise ValueError("Unexpected reflection status")
        lesson, evidence = verified_lesson(cell, outcome, scope, episode, report)
        return lesson, {**details, **evidence, "status": "ok"}
    except (ValueError, KeyError, OSError, TypeError, IndexError) as error:
        return None, {**details, "status": "invalid", "reason": str(error)}
