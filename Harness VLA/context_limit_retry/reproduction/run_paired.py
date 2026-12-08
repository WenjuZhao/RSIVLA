"""Run matched LIBERO-Pro trials on explicitly selected GPUs and resume from disk."""

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import signal
from statistics import median
import subprocess
import sys
import time

from verify_episode import verify


HERE = Path(__file__).resolve().parent
METHODS = ("pi05", "qwen")
DEFAULT_SUITES = ("libero_object_task", "libero_object_swap")
SUITES = [f"libero_{family}_{kind}" for family in ("object", "spatial", "goal", "10")
          for kind in ("task", "swap")]
POLL_SECONDS = 3


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path):
    try:
        return json.loads(path.read_bytes())
    except (FileNotFoundError, ValueError):
        return None


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def sha256(path):
    stat = path.stat()
    identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    # Two writes within one filesystem clock tick can carry identical stat
    # fields. Cache only files old enough for that tick to have elapsed.
    if time.time_ns() - max(stat.st_mtime_ns, stat.st_ctime_ns) < 2_000_000_000:
        return file_sha256(path)
    return cached_sha256(path, identity)


@lru_cache(maxsize=16384)
def cached_sha256(path, identity):
    """Read unchanged inputs once per coordinator, using local file identity as the cache key."""
    return file_sha256(path)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_identity(path, *, weights=False):
    """Hash bundle names and contents. Bind multi-GB weight blobs to their local file identity."""
    root = path.resolve(strict=True)
    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
    if not files:
        raise ValueError(f"No files in evaluation input {root}")
    entries = {}
    for item in files:
        label = item.name if root.is_file() else item.relative_to(root).as_posix()
        if weights and item.stat().st_size >= 64 << 20:
            stat = item.stat()
            entries[label] = {"resolved": str(item.resolve()), "device": stat.st_dev, "inode": stat.st_ino,
                              "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns}
        else:
            entries[label] = sha256(item)
    digest = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
    return {"path": str(root), "files": len(files), "sha256_manifest": digest}


def protocol_identity():
    repo = (HERE.parent / "RPent").resolve(strict=True)
    adapters = {p.name: sha256(p) for p in sorted(HERE.iterdir()) if p.is_file()
                and p.name != "progress_report.py" and (p.suffix in {".py", ".sh"} or p.match("requirements-*.txt"))}
    for required in ("run_one.py", "run_direct.py", "run_qwen.py", "compact_history.py", "limit_history.py"):
        if required not in adapters:
            raise ValueError(f"Missing evaluation adapter {HERE / required}")
    sources = {p.relative_to(repo).as_posix(): sha256(p) for directory in ("rpent", "robots")
               for p in sorted((repo / directory).rglob("*")) if p.is_file()
               and "__pycache__" not in p.parts and p.suffix != ".pyc"}
    source_digest = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    models = Path("/disk1/wjzh/LLMDM/models")
    memory = repo / "resources/libero"
    config_file = HERE / ".sim-config/config.yaml"
    sim = json.loads(config_file.read_bytes())
    model_defaults = {
        "QWEN_CHECKPOINT": models / "Qwen3.8-27B",
        "PI05_CHECKPOINT_PATH": models / "RLinf-Pi05-LIBERO-130-fullshot-SFT",
        "SAM3_CHECKPOINT_PATH": models / "sam3/sam3.pt",
    }
    checkpoints = {key: tree_identity(Path(os.getenv(key) or value), weights=True)
                   for key, value in model_defaults.items()}
    settings = {key: os.getenv(key) or default for key, default in {
        "QWEN_MAX_MODEL_LEN": "65536", "QWEN_GPU_MEMORY_UTILIZATION": "0.76",
        "QWEN_RUNTIME": "/disk1/wjzh/LLMDM/runtimes/qwen38-vllm0191",
        "VLA_PYTHON": "/home/wjzh/project/VLA_Tra/.venvs/hime-pi05/bin/python",
        "LIBERO_ROBOT_BASE": None, "ROBOT_PLATFORM": "LIBERO",
    }.items()}
    # The paired runner always starts its own Qwen on one GPU. GPU ordinals
    # and ephemeral endpoint ports can vary without changing the protocol.
    return {
        "adapter_sha256": adapters,
        "adapter_symlinks": {name: os.readlink(HERE / name) for name in adapters if (HERE / name).is_symlink()},
        "rpent_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        "rpent_worktree_sha256": source_digest, "runtime_settings": settings,
        "planner": {"model": "Qwen3.8-27B", "max_turns": 100, "planner_timeout_s": 1200,
                    "max_tokens": 8192, "retained_images": 4, "enable_thinking": False,
                    "history_compaction": {"trigger": "ModelContextWindowExceededError", "same_request_retries": 1,
                                           "keep_reduced_history": True}},
        "checkpoints": checkpoints, "pi_tokenizer": tree_identity(HERE / ".vla-runtime/openpi/big_vision"),
        "memory": tree_identity(memory), "sim_config_sha256": sha256(config_file),
        "simulation_inputs": {key: tree_identity(Path(sim[key])) for key in ("bddl_files", "init_states", "assets")},
    }


def protocol_matches(expected):
    try:
        return protocol_identity() == expected
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"{utc_now()} Could not validate evaluation inputs: {exc}", flush=True)
        return False


def try_lock(path):
    lock = path.open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return None
    return lock


def gpu_available(gpu, method):
    def query(field):
        return subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu), field, "--format=csv,noheader,nounits"],
            text=True, timeout=10).strip()

    total, used, utilization = map(int, query("--query-gpu=memory.total,memory.used,utilization.gpu").split(","))
    # The measured single-card Qwen run used 79,333 MiB. Leave the card to its
    # existing user even if their workload is currently idle or uses little VRAM.
    required = 79333 if method == "qwen" else 12288
    if total < required:
        raise RuntimeError(f"GPU {gpu} capacity {total} MiB is below {method}'s budget {required} MiB")
    if used > 1024 or total - used < required or utilization > 5:
        return False
    return not query("--query-compute-apps=pid")


@dataclass(frozen=True)
class Scene:
    suite: str
    task: int
    seed: int

    def directory(self, root, method):
        return root / self.suite / f"task-{self.task}_seed-{self.seed}" / method


def scored_result(attempt):
    episode = attempt / "episode"
    worker = read_json(attempt / "worker.json") or {}
    if worker.get("protocol_mismatch"):
        return None
    # A native terminal can precede a truncated transcript, a failed video
    # encoder or even an inconclusive summary. Recompute from native records.
    summary = verify(episode, inspect_video=False)
    if not summary or summary.get("verdict") not in {"success", "failure"}:
        return None
    native = summary.get("native") or {}
    return {"verdict": summary["verdict"], "initial_rgb_sha256": summary.get("initial_rgb_sha256"),
            "task_language": native.get("task_language"), "initial_rgb_size": summary.get("initial_rgb_size"),
            "wall_s": worker.get("wall_s"), "attempt": str(attempt)}


def pair_status(arms):
    if not all(method in arms for method in METHODS):
        return "incomplete"
    a, b = (arms[key] for key in METHODS)
    if not a["initial_rgb_sha256"] or not b["initial_rgb_sha256"]:
        return "missing_initial_rgb"
    if a["initial_rgb_sha256"] != b["initial_rgb_sha256"] or a.get("initial_rgb_size") != b.get("initial_rgb_size"):
        return "different_initial_rgb"
    if any(not isinstance(v.get("task_language"), str) or not v["task_language"].strip() for v in (a, b)):
        return "missing_task_language"
    if a["task_language"] != b["task_language"]:
        return "different_task_language"
    return "matched"


def statistics(rows):
    matched = [row for row in rows if row["status"] == "matched"]
    wins = Counter()
    times = {key: [] for key in METHODS}
    for row in matched:
        arms = row["arms"]
        successes = [key for key in METHODS if arms[key]["verdict"] == "success"]
        wins["both" if len(successes) == 2 else successes[0] if successes else "neither"] += 1
        for key in METHODS:
            if arms[key]["wall_s"] is not None:
                times[key].append(arms[key]["wall_s"])
    return {"scheduled_pairs": len(rows), "matched_pairs": len(matched),
            "paired_outcomes": {key: wins[key] for key in (*METHODS, "both", "neither")},
            "successes": {key: wins[key] + wins["both"] for key in METHODS},
            "median_arm_wall_s": {key: median(values) if values else None for key, values in times.items()}}


def progress(root, results, active=None, paused=None):
    rows = [{**vars(scene), "status": pair_status(arms), "arms": arms} for scene, arms in results.items()]
    totals = statistics(rows)
    by_suite = {suite: statistics([r for r in rows if r["suite"] == suite])
                for suite in dict.fromkeys(r["suite"] for r in rows)}
    workers = [{"gpu": gpu, "method": job.method, **vars(job.scene), "attempt": str(job.attempt)}
               for gpu, job in (active or {}).items()]
    report = {"updated_utc": utc_now(), **totals, "by_suite": by_suite,
              "active": workers, "paused": paused, "pairs": rows}
    write_json(root / "progress.json", report)
    from progress_report import write_progress_report
    write_progress_report(root, report)
    return totals["matched_pairs"]


def policy_notices():
    files = {}
    for path in Path.home().glob("GPU_POLICY_NOTICE*"):
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        files[str(path)] = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
    return files


def balanced_index(pending, active, results):
    workers = Counter(job.method for job in active.values())
    backlog = Counter(method for _, method in pending)
    observations = {method: [arms[method]["wall_s"] for arms in results.values()
                             if method in arms and arms[method]["wall_s"] is not None]
                    for method in METHODS}
    # Wall-time estimates from the pre-formal pilot. Each arm replaces its
    # estimate independently as soon as it has a completed observation.
    pilot_seconds = {"pi05": 75.0, "qwen": 300.0}
    duration = {key: median(values) if values else pilot_seconds[key]
                for key, values in observations.items()}
    # Keep each unfinished method moving, then allocate more GPUs to the work
    # with the largest estimated remaining wall time per worker.
    method = max(backlog, key=lambda key: (workers[key] == 0,
                                           (backlog[key] + workers[key]) * duration[key] / (workers[key] + 1)))
    other = "qwen" if method == "pi05" else "pi05"
    in_flight = {job.scene for job in active.values() if job.method == other}
    return min((i for i, (_, key) in enumerate(pending) if key == method),
               key=lambda i: (other not in results[pending[i][0]], pending[i][0] not in in_flight, i))


@dataclass
class Job:
    scene: Scene
    method: str
    attempt: Path
    process: subprocess.Popen
    gpu_lock: object
    started: float
    metadata: dict

    def finish(self):
        self.metadata.update(returncode=self.process.returncode, finished_utc=utc_now(),
                             wall_s=round(time.monotonic() - self.started, 2))
        write_json(self.attempt / "worker.json", self.metadata)
        self.gpu_lock.close()
        return scored_result(self.attempt)


def launch(root, scene, method, gpu, gpu_lock, batch_lock, args):
    parent = scene.directory(root, method)
    parent.mkdir(parents=True, exist_ok=True)
    attempt = parent / f"attempt-{1 + len(list(parent.glob('attempt-*'))):04d}"
    attempt.mkdir()
    cmd = [sys.executable, "-B", str(HERE / "run_one.py"), "--single-gpu", str(gpu),
           "--planner", method, "--suite", scene.suite, "--task", str(scene.task),
           "--seed", str(scene.seed), "--max-episode-steps", str(args.episode_steps),
           "--output-dir", str(attempt / "episode")]
    metadata = {"started_utc": utc_now(), "gpu": gpu, "method": method, **vars(scene), "argv": cmd}
    write_json(attempt / "worker.json", metadata)
    now = time.monotonic()
    with (attempt / "launcher.log").open("x") as log:
        # A surviving worker keeps both locks if the coordinator is interrupted.
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                   pass_fds=(gpu_lock.fileno(), batch_lock.fileno()))
    print(f"{utc_now()} GPU {gpu} started {scene.suite} task {scene.task} seed {scene.seed} {method}",
          flush=True)
    return Job(scene, method, attempt, process, gpu_lock, now, metadata)


def run(args):
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    gpu_locks = Path("/tmp") / f"rpent-gpu-locks-{os.getuid()}"
    gpu_locks.mkdir(mode=0o700, exist_ok=True)
    scenes = [Scene(suite, task, seed) for seed in args.seeds for task in args.tasks for suite in args.suites]
    manifest = {"max_episode_steps": args.episode_steps, "methods": list(METHODS),
                "scenes": [vars(s) for s in scenes]}
    notices = policy_notices()
    with ExitStack() as stack:
        batch_lock = try_lock(root / "batch.lock")
        if batch_lock is None:
            raise RuntimeError(f"A coordinator or episode still owns {root}")
        stack.enter_context(batch_lock)
        plan = root / "plan.json"
        previous = read_json(plan)
        manifest["seed_waves"] = args.seed_waves
        manifest["protocol"] = protocol_identity()
        if plan.exists() and previous != manifest:
            raise ValueError("The batch plan or evaluation protocol differs. Keep this directory for review "
                             "and start a fresh batch for the new protocol.")
        if not plan.exists():
            if next(root.glob("*/task-*_seed-*/*/attempt-*"), None):
                raise ValueError("Existing attempts have no plan.json. Use a fresh output directory.")
            write_json(plan, manifest)
        results = {s: {} for s in scenes}
        for scene in scenes:
            for method in METHODS:
                for attempt in sorted(scene.directory(root, method).glob("attempt-*")):
                    score = scored_result(attempt)
                    if score is not None:
                        results[scene][method] = score
                        break
        progress(root, results)
        tried = set()
        active = {}
        preferred_gpu = {}
        dedicated = args.pi05_gpu is not None
        lanes = ([args.pi05_gpu] if dedicated else []) + args.gpus
        paused = None
        last_idle_notice = 0.0
        protocol_changed = False
        try:
            while True:
                changed = False
                new_notices = [path for path, stamp in policy_notices().items() if notices.get(path) != stamp]
                if new_notices and paused is None:
                    paused = f"GPU policy notice updated: {', '.join(new_notices)}"
                    changed = True
                finished = [(gpu, job) for gpu, job in active.items() if job.process.poll() is not None]
                checked_protocol = False
                if finished and not protocol_changed:
                    protocol_changed = not protocol_matches(manifest["protocol"])
                    checked_protocol = True
                    if protocol_changed:
                        paused = "Evaluation inputs changed during the batch. In-flight attempts excluded."
                        changed = True
                for gpu, job in finished:
                    if protocol_changed:
                        job.metadata["protocol_mismatch"] = True
                    score = job.finish()
                    if score is not None:
                        results[job.scene][job.method] = score
                    signal_exit = job.process.returncode < 0 or job.process.returncode in (129, 130, 137, 143)
                    with (job.attempt / "launcher.log").open(errors="replace") as log:
                        service_exit = any(re.match(r"^(?:env|sam3|qwen|vla) service exited \(-?\d+\);", line)
                                           for line in log)
                    if paused is None and (score is None or signal_exit or service_exit):
                        paused = f"GPU {gpu}: interrupted or inconclusive episode in {job.attempt}"
                    verdict = score["verdict"] if score else "inconclusive; preserved for resume"
                    print(f"{utc_now()} GPU {gpu} {job.scene} {job.method}: {verdict}", flush=True)
                    del active[gpu]
                    changed = True
                if paused is None:
                    invalid = next(((scene, pair_status(arms)) for scene, arms in results.items()
                                    if len(arms) == len(METHODS) and pair_status(arms) != "matched"), None)
                    if invalid:
                        paused = f"Pairing check failed for {invalid[0]}: {invalid[1]}"
                        changed = True
                if paused is not None:
                    if changed:
                        progress(root, results, active, paused)
                        print(f"{utc_now()} Dispatch paused. {paused}", flush=True)
                    if not active:
                        break
                    time.sleep(POLL_SECONDS)
                    continue

                taken = {job.scene for job in active.values()}
                pending = []
                wave_seed = next((s.seed for s in scenes if pair_status(results[s]) != "matched"), None)
                first_harness_pending = args.first_harness_alone and "qwen" not in results[scenes[0]]
                for scene in scenes:
                    if first_harness_pending and scene != scenes[0]:
                        continue
                    if args.seed_waves and scene.seed != wave_seed:
                        continue
                    if not (dedicated or args.auto_balance) and scene in taken:
                        continue
                    for method in METHODS:
                        if first_harness_pending and method != "qwen":
                            continue
                        if method not in results[scene] and (scene, method) not in tried:
                            pending.append((scene, method))
                            if not (dedicated or args.auto_balance):
                                break
                if not pending and not active:
                    break
                for gpu in lanes:
                    if args.max_parallel is not None and len(active) >= args.max_parallel:
                        break
                    if not pending or gpu in active:
                        continue
                    if dedicated:
                        assigned = "pi05" if gpu == args.pi05_gpu else "qwen"
                        index = next((i for i, (_, method) in enumerate(pending) if method == assigned), None)
                        if index is None:
                            continue
                    elif args.auto_balance:
                        index = balanced_index(pending, active, results)
                    else:
                        index = next((i for i, (s, _) in enumerate(pending) if preferred_gpu.get(s) == gpu), 0)
                    scene, method = pending[index]
                    gpu_lock = try_lock(gpu_locks / f"gpu-{gpu}.lock")
                    if gpu_lock is None:
                        continue
                    try:
                        if not gpu_available(gpu, method):
                            gpu_lock.close()
                            continue
                        if not checked_protocol:
                            protocol_changed = not protocol_matches(manifest["protocol"])
                            checked_protocol = True
                        if protocol_changed:
                            paused = "Evaluation inputs changed during the batch. Dispatch paused."
                            changed = True
                            gpu_lock.close()
                            print(f"{utc_now()} {paused}", flush=True)
                            break
                        job = launch(root, scene, method, gpu, gpu_lock, batch_lock, args)
                    except BaseException:
                        gpu_lock.close()
                        raise
                    tried.add((scene, method))
                    preferred_gpu[scene] = gpu
                    active[gpu] = job
                    pending.pop(index)
                    changed = True
                if changed:
                    progress(root, results, active, paused)
                if not active and time.monotonic() - last_idle_notice >= 60:
                    print(f"{utc_now()} Waiting for an idle selected GPU", flush=True)
                    last_idle_notice = time.monotonic()
                time.sleep(POLL_SECONDS)
        except KeyboardInterrupt:
            paused = "Coordinator interrupted by a signal. Active episode artifacts were preserved."
            raise
        finally:
            for job in active.values():
                if job.process.poll() is None:
                    try:
                        os.killpg(job.process.pid, signal.SIGINT)
                    except ProcessLookupError:
                        pass
            for job in active.values():
                job.process.wait()
                if protocol_changed:
                    job.metadata["protocol_mismatch"] = True
                score = job.finish()
                if score is not None:
                    results[job.scene][job.method] = score
            matched = progress(root, results, paused=paused)
    print(f"{matched}/{len(scenes)} matched pairs. {root / 'progress.json'}", flush=True)
    return 0 if matched == len(scenes) else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs="+", type=int, required=True,
                        help="Physical worker GPUs. With --pi05-gpu these run only Qwen Harness.")
    parser.add_argument("--max-parallel", type=int,
                        help="Maximum number of concurrent episodes across candidate GPUs.")
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--pi05-gpu", type=int,
                        help="Reserve this additional physical GPU for direct pi05 throughout the batch")
    layout.add_argument("--auto-balance", action="store_true",
                        help="Assign each idle GPU by remaining work and observed wall times for both methods")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=DEFAULT_SUITES)
    parser.add_argument("--tasks", nargs="+", type=int, choices=range(10), default=list(range(10)))
    parser.add_argument("--seeds", nargs="+", type=int, default=[3, 4])
    parser.add_argument("--seed-waves", action="store_true",
                        help="Complete and validate every pair for one seed before dispatching the next seed")
    parser.add_argument("--first-harness-alone", action="store_true",
                        help="Complete the first real Harness rollout before opening the remaining GPU lanes")
    parser.add_argument("--episode-steps", "--max-episode-steps", type=int, default=10000,
                        help="Shared environment step limit for both methods")
    args = parser.parse_args()
    for name in ("gpus", "tasks", "seeds", "suites"):
        values = getattr(args, name)
        if len(set(values)) != len(values):
            parser.error(f"--{name} contains a duplicate")
    if min(args.gpus) < 0 or min(args.seeds) < 0 or args.episode_steps < 1:
        parser.error("GPUs and seeds must be nonnegative; --episode-steps must be positive")
    if args.max_parallel is not None and args.max_parallel < 1:
        parser.error("--max-parallel must be positive")
    if args.pi05_gpu is not None and (args.pi05_gpu < 0 or args.pi05_gpu in args.gpus):
        parser.error("--pi05-gpu must be nonnegative and separate from --gpus")
    def interrupt(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    try:
        return run(args)
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, subprocess.SubprocessError, RuntimeError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
