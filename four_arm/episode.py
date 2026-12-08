"""Run the native-scored planner, then reflect on its recorded trajectory."""

import json
import os
from pathlib import Path
import signal
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "Harness VLA")]
from qwen_terminal import episode as native  # noqa: E402
from reproducible import compare, qwen_seed  # noqa: E402
from rsi_eval import reflection  # noqa: E402


def scored_verdict(episode):
    summary = compare.read_json(episode / "summary.json")
    if (
        summary.get("verdict") not in {"success", "failure"}
        or summary.get("runner_error")
        or "time budget" in summary.get("reason", "")
        or (episode / "infrastructure_error.json").exists()
    ):
        return None
    # The native scorer can notice success before a later watchdog event. Use
    # the same finalized-transcript check as the independent rollout verifier.
    try:
        compare.planner_transcript(episode, compare.read_rows(episode / "qwen_requests.jsonl"))
    except compare.IncompleteEvidence:
        return None
    return summary["verdict"]


def reflect_on_rollout(episode, scope, endpoint, master_seed):
    verdict = scored_verdict(episode)
    if verdict is None:
        return
    config = compare.read_json(episode / "configuration.json")
    wire = {}

    def audited_post(url, request, timeout):
        reply = reflection._local_post(url, request, timeout)
        wire["request"] = request
        wire["decisions"] = [
            {"message": choice["message"], "finish_reason": choice["finish_reason"]}
            for choice in reply["choices"]
        ]
        return reply

    transport = qwen_seed.reflection_transport(
        audited_post,
        base_seed=master_seed,
        suite=config["suite"],
        task=config["task"],
        scene_seed=config["seed"],
        journal=episode / "qwen_requests.jsonl",
    )
    record = reflection.generate_reflection(
        episode, scope, base_url=endpoint, verdict=verdict, transport=transport
    )
    files = {"reflection.json": record}
    if "decisions" in wire:
        files = {"reflection_wire.json": wire, **files}
    for name, data in files.items():
        temporary = episode / (name + ".partial")
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(episode / name)
    print(f"Online {scope} reflection: {record['status']}", flush=True)


def main():
    arm = int(os.environ["RSIVLA_ARM"])
    if arm in {1, 2}:
        return native.main()
    if arm not in {3, 4}:
        raise ValueError("Unknown online RSI arm")
    scope = "task" if arm == 3 else "action"
    episode = Path(os.environ["RSIVLA_EPISODE"])
    services = native.frozen.run_one
    wait = services.wait_for_qwen
    stop_all = services.stop_services
    qwen = None
    endpoint = None

    def remember_server(url, process, watched):
        nonlocal qwen, endpoint
        if process is None:
            raise ValueError("Each online RSI episode needs its own seeded Qwen service")
        qwen, endpoint = process, url
        return wait(url, process, watched)

    def release_rollout_services(processes):
        # Keep the genuine local Qwen worker for the retrospective call while
        # releasing the simulation, SAM3, and policy workers on the normal path.
        stop_all([process for process in processes if process is not qwen])

    try:
        with (
            patch.object(services, "wait_for_qwen", remember_server),
            patch.object(services, "stop_services", release_rollout_services),
        ):
            code = native.main()
        if code in (0, 1):
            reflect_on_rollout(episode, scope, endpoint, int(os.environ["RSIVLA_MASTER"]))
        return code
    finally:
        if qwen is not None:
            services.stop_service(qwen)


if __name__ == "__main__":

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, stop)
    raise SystemExit(main())
