"""Summarize one RPent LIBERO episode. Exit 0 for success, 1 for failure, 2 otherwise."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess


def video_info(path):
    if not path.is_file():
        return None
    info = {"file": path.name, "bytes": path.stat().st_size}
    if shutil.which("ffprobe"):
        try:
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=width,height,nb_frames,duration",
                 "-of", "json", str(path)], capture_output=True, text=True,
                check=True, timeout=20,
            )
            info.update(json.loads(probe.stdout)["streams"][0])
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError) as exc:
            info["probe_error"] = str(exc)
    return info


def read_object(path):
    try:
        value = json.loads(path.read_bytes())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, RecursionError):
        return {}


def verify(directory, *, inspect_video=True):
    summary = {"run_directory": str(directory.resolve()), "verdict": "inconclusive"}
    states = directory / "states.json"
    steps = read_object(states).get("steps")
    if not isinstance(steps, list) or not steps:
        summary["reason"] = "No valid native environment state was recorded."
        return summary

    counts = Counter()
    policy_calls = policy_chunks = 0
    language = None
    language_changed = False
    for index, step in enumerate(steps):
        if (not isinstance(step, dict) or type(step.get("step_idx")) is not int
                or step["step_idx"] != index
                or type(step.get("terminated")) is not bool or type(step.get("truncated")) is not bool):
            summary["reason"] = "The native state sequence is incomplete or has invalid termination flags."
            return summary
        extras = step.get("extras")
        instruction = extras.get("task_language") if isinstance(extras, dict) else None
        if isinstance(instruction, str) and instruction.strip():
            if language is not None and instruction != language:
                language_changed = True
            language = instruction
        command = step.get("command")
        name = command.get("action") if isinstance(command, dict) else None
        if isinstance(name, str):
            counts[name] += 1
            if name in ("pi0_pick", "pi0_doubled"):
                policy_calls += 1
                result = step.get("result")
                chunks = result.get("chunks_used") if isinstance(result, dict) else None
                if type(chunks) is int:
                    policy_chunks += chunks
        if step["terminated"] or step["truncated"]:
            break
    summary["native"] = {
        "file": states.name, "step_idx": step["step_idx"], "terminated": step["terminated"],
        "truncated": step["truncated"], "task_language": None if language_changed else language,
    }
    summary["recorded_actions"] = {
        "total": sum(counts.values()), "by_name": dict(sorted(counts.items())),
        "vla_primitive_calls": policy_calls, "vla_chunks_reported": policy_chunks,
    }
    if step["terminated"]:
        summary.update(verdict="success", reason="The native LIBERO termination predicate is true.")
    elif step["truncated"]:
        summary.update(verdict="failure", reason="The native environment truncated before success.")

    initial_camera = directory / "agentview_policy.png" / "00.png"
    try:
        from PIL import Image
        with Image.open(initial_camera) as image:
            summary["initial_rgb_sha256"] = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
            summary["initial_rgb_size"] = list(image.size)
    except Exception as exc:  # Image decoding is optional for the individual native verdict.
        summary["initial_rgb_error"] = str(exc)
    if inspect_video:
        try:
            summary["video"] = video_info(directory / "episode.mp4")
        except (OSError, ValueError, TypeError) as exc:
            summary["video"] = {"probe_error": str(exc)}

    transcripts = sorted(directory.glob("transcript_*.json"))
    transcript = read_object(transcripts[0]) if len(transcripts) == 1 else {}
    if len(transcripts) == 1:
        summary["transcript_file"] = transcripts[0].name
    if transcripts and not transcript:
        summary["transcript_error"] = "Invalid or ambiguous planner transcript."
    stats = transcript.get("stats")
    stats = stats if isinstance(stats, dict) else {}
    if transcript:
        summary["task"] = {k: transcript.get(k) for k in ("suite", "task", "seed", "model")}
        summary["planner"] = {
            "finish": transcript.get("finish"), "elapsed_s": transcript.get("elapsed_s"),
            **{k: stats[k] for k in ("backend", "turns_used", "tool_calls",
                                     "total_input_tokens", "total_cached_input_tokens",
                                     "total_output_tokens", "total_reasoning_tokens") if k in stats},
        }
    if summary["verdict"] != "inconclusive":
        return summary

    # The native goal is still false. Only a recorded method endpoint can
    # establish failure. An interrupted transcript can contain physical actions.
    try:
        lines = (directory / "run.log").read_text(errors="replace").splitlines()
    except OSError:
        lines = []
    errors = [line for line in lines if re.search(r" E \[(?:agent|api_loop)\] ", line)]
    if errors:
        summary["runner_error"] = errors[-1]
    if (directory / "infrastructure_error.json").exists():
        summary["reason"] = "A required worker service exited before native termination."
        return summary
    launcher = directory.parent / "launcher.log"
    if launcher.is_file():
        with launcher.open(errors="replace") as logfile:
            if any(re.match(r"^(?:env|sam3|qwen|vla) service exited \(-?\d+\);", line) for line in logfile):
                summary["reason"] = "A required worker service exited before native termination."
                return summary

    worker = read_object(directory.parent / "worker.json")
    returncode = worker.get("returncode")
    if isinstance(returncode, int) and (returncode < 0 or returncode in (129, 130, 137, 143)):
        summary["reason"] = "The worker was interrupted before native termination."
        return summary

    error = errors[-1] if errors else ""
    turn_limit = any(re.search(r" \[api_loop\] (?:reached max_turns=\d+\. Stopping\.|usage limit reached:)", line)
                     for line in lines)
    config = read_object(directory / "configuration.json")
    maximum, used = config.get("max_turns"), stats.get("turns_used")
    if type(maximum) is int and maximum > 0 and type(used) is int and used >= maximum:
        turn_limit = True
    if re.search(r"(?:Codex SDK|API planner) timed out after [0-9.]+s", error):
        summary.update(verdict="failure", reason="The planner exhausted its episode time budget.")
    elif (re.search(r"(?:status_code.?[:=] ?400|\b400\b|context_length_exceeded)", error, re.I)
          and re.search(r"context_length_exceeded|maximum context length|context window|exceeds? (?:the )?max(?:imum)? model len|"
                        r"max_tokens.{0,30}too large", error, re.I)):
        summary.update(verdict="failure", reason="The planner request exceeded the model context or token capacity.")
    elif re.search(r"UnexpectedModelBehavior:.*(?:Exceeded maximum (?:output |tool )?retries|exceeded max(?:imum)? retries count)", error, re.I):
        summary.update(verdict="failure", reason="The model exhausted its allowed response retries.")
    elif errors:
        summary["reason"] = "The runner reported an error before a native terminal state."
    elif turn_limit:
        summary.update(verdict="failure", reason="The planner exhausted its allowed turns before success.")
    elif isinstance(transcript.get("finish"), dict) and transcript["finish"].get("_finish") is True:
        summary.update(verdict="failure", reason="The planner finished with the native goal unsatisfied.")
    elif any(" [api_loop] model ended turn without a tool call. Stopping." in line for line in lines):
        summary.update(verdict="failure", reason="The model ended the rollout with the native goal unsatisfied.")
    else:
        summary["reason"] = "An unfinished or interrupted rollout has no task verdict."
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--output", type=Path, help="Also write the summary to this JSON file.")
    args = parser.parse_args()
    try:
        result = verify(args.run_directory)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        result = {"run_directory": str(args.run_directory.resolve()), "verdict": "inconclusive",
                  "reason": f"Invalid episode artifacts: {exc}"}
    encoded = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        temporary = args.output.with_name("." + args.output.name + ".tmp")
        temporary.write_text(encoded + "\n")
        temporary.replace(args.output)
    print(encoded)
    return {"success": 0, "failure": 1, "inconclusive": 2}[result["verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
