"""Run one paired-study cell from fresh services, then verify its independent repetitions."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid

from identity import checkpoint_digests, file_sha, gpu_info, runtimes

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPRO = ROOT / 'Harness VLA/context_limit_retry/reproduction'
PLANNER = REPRO / '.venv-planner/bin/python'
HISTORICAL = ROOT / 'scheme5/results'
sys.path.insert(0, str(REPRO))
import run_paired as paired


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    temp = path.with_suffix('.partial')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def locked(stack, file):
    lock = paired.try_lock(file)
    if lock is None:
        raise RuntimeError(f'Another run owns {file}')
    return stack.enter_context(lock)


def await_release(gpu, method, seconds):
    deadline = time.monotonic() + seconds
    while not paired.gpu_available(gpu, method):
        if time.monotonic() >= deadline:
            raise RuntimeError(f'GPU {gpu} is occupied; resume when it becomes available')
        time.sleep(3)


def snapshot(args, staging, known):
    if args.arm < 3:
        return {}, None
    if args.bank:
        path = args.bank
    elif known:
        path = HISTORICAL / 'banks' / known['bank']
        if file_sha(path) != path.stem:
            raise ValueError('Historical bank content changed')
    else:
        raise ValueError('For a new RSI scene, supply its pre-episode task/action snapshots using --bank.')
    bank = read(path)
    digest = file_sha(path)
    if args.arm == 5:
        frozen = staging / (digest + '.json')
        shutil.copyfile(path, frozen)
        return {'FUSION_BANK': str(frozen), 'FUSION_AUDIT_LOG': str(staging / 'episode/gate_events.jsonl')}, digest
    lessons = bank[{3: 'task', 4: 'action'}[args.arm]]
    frozen = staging / 'rsi_memory.txt'
    frozen.write_bytes('\n'.join(json.dumps(x, ensure_ascii=False, separators=(',', ':')) for x in lessons).encode())
    memory_hash = file_sha(frozen)
    return {'RSI_MEMORY_SNAPSHOT': str(frozen), 'RSI_MEMORY_SHA256': memory_hash}, memory_hash


def run_once(args, staging, archive, ordinal, protocol, env, locks):
    from runtime_seed import configure_environment

    episode = staging / 'episode'
    seeded = configure_environment(args.master_seed, args.suite, args.task, args.seed, episode / 'runtime')
    environment = os.environ.copy()
    environment.update(seeded)
    environment.update(env, RSIVLA_MASTER=str(args.master_seed), RSIVLA_ARM=str(args.arm),
                       RSIVLA_EPISODE=str(episode), QWEN_MAX_MODEL_LEN='65536', QWEN_GPU_MEMORY_UTILIZATION='0.76')
    archive.mkdir()
    save(archive / 'run.json', {'run_id': str(uuid.uuid4()), 'ordinal': ordinal})
    save(archive / 'protocol.json', protocol)
    command = [str(PLANNER), '-u', '-B', str(HERE / 'episode.py'),
               '--planner', 'pi05' if args.arm == 1 else 'qwen', '--suite', args.suite,
               '--task', str(args.task), '--seed', str(args.seed), '--single-gpu', str(args.gpu),
               '--max-episode-steps', '10000', '--planner-timeout-s', str(args.timeout),
               '--output-dir', str(episode)]
    print(f"Starting independent run {ordinal} on GPU {args.gpu}", flush=True)
    try:
        with (archive / 'launcher.log').open('w') as log:
            process = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                       pass_fds=tuple(lock.fileno() for lock in locks))
            try:
                code = process.wait()
            except BaseException:
                process.terminate()
                process.wait()
                raise
    finally:
        if episode.exists():
            shutil.move(str(episode), str(archive / 'episode'))
    scored = archive / 'episode/summary.json'
    summary = read(scored) if scored.exists() else {}
    verdict = summary.get('verdict')
    if (code not in (0, 1) or verdict not in ('success', 'failure') or
            'time budget' in summary.get('reason', '') or summary.get('runner_error') or
            (archive / 'episode/infrastructure_error.json').exists()):
        raise RuntimeError(f'Incomplete rollout in {archive}; see launcher.log and episode/summary.json')
    if protocol['historical_initial_rgb'] and summary.get('initial_rgb_sha256') != protocol['historical_initial_rgb']:
        raise RuntimeError(f'Initial observation differs from the historical scene: {archive}')
    print(f"Run {ordinal}: {verdict}", flush=True)


def main():
    from compare import episode_evidence

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', type=int, choices=range(1, 6), required=True)
    parser.add_argument('--suite', required=True)
    parser.add_argument('--task', type=int, required=True)
    parser.add_argument('--seed', type=int, required=True, help='LIBERO scene seed')
    parser.add_argument('--master-seed', type=int, default=20261128, help='Independent model/policy RNG seed')
    parser.add_argument('--gpu', type=int, default=4)
    parser.add_argument('--bank', type=Path, help='Frozen pre-episode task/action bank (defaults to paired historical snapshot)')
    parser.add_argument('--timeout', type=int, default=1200, help='Wall-clock watchdog; timeouts are inconclusive')
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--output', type=Path, required=True, help='Archive directory')
    parser.add_argument('--resume', action='store_true', help='Verify and continue an existing archive')
    args = parser.parse_args()
    if (not re.fullmatch(r'libero_[a-z0-9_]+', args.suite) or min(args.seed, args.task, args.gpu) < 0
            or not 0 <= args.master_seed < 2**32 or args.repeats < 1 or args.timeout <= 0):
        parser.error('Invalid suite, seed, device or run budget.')
    output = args.output.resolve()
    state = Path('/tmp') / f'rsivla-repro-{os.getuid()}'
    state.mkdir(mode=0o700, exist_ok=True)
    if state.stat().st_uid != os.getuid() or state.is_symlink():
        raise RuntimeError('Invalid staging root')
    if output.is_relative_to(state):
        parser.error('Keep archives outside the stable working directory.')
    key = f'{args.suite}_{args.task}_{args.seed}'
    staging = state / key
    staging.mkdir(mode=0o700, exist_ok=True)
    lock_dir = Path('/tmp') / f'rpent-gpu-locks-{os.getuid()}'
    lock_dir.mkdir(mode=0o700, exist_ok=True)
    with ExitStack() as stack:
        scene_lock = locked(stack, staging / 'scene.lock')
        gpu_lock = locked(stack, lock_dir / f'gpu-{args.gpu}.lock')
        if not paired.gpu_available(args.gpu, 'pi05' if args.arm == 1 else 'qwen'):
            raise RuntimeError(f'GPU {args.gpu} is already occupied')
        if (staging / 'episode').exists():
            raise RuntimeError(f'Unarchived interrupted episode in {staging}; preserve it before restarting')
        if args.resume and not (output / 'protocol.json').is_file():
            raise RuntimeError('A resumable archive requires its original protocol.json')
        output.mkdir(parents=True, exist_ok=args.resume)
        status = {'status': 'running', 'verified': False, 'completed': 0, 'planned': args.repeats}
        updating_archive = not args.resume
        if updating_archive:
            save(output / 'status.json', status)
        try:
            historical = read(HISTORICAL / 'plan.json')
            reference = paired.protocol_identity()
            if reference != historical['protocol']:
                raise RuntimeError('Archived evaluation dependencies changed')
            case = historical['cases'].get(key)
            env, memory_hash = snapshot(args, staging, case)
            protocol = {
                'version': 'seeded-rollout-v1', 'arm': args.arm, 'suite': args.suite, 'task': args.task,
                'scene_seed': args.seed, 'master_seed': args.master_seed, 'gpu': gpu_info(args.gpu),
                'watchdog_s': args.timeout, 'timeout_scoring': 'inconclusive',
                'historical_initial_rgb': case['rgb'] if case else None,
                'memory_sha256': memory_hash, 'working_directory': str(staging / 'episode'),
                'reference': reference,
                'code': {p.relative_to(ROOT).as_posix(): file_sha(p) for p in
                         [*sorted(HERE.glob('*.py')), HERE / 'bootstrap/sitecustomize.py', ROOT / 'object_lan_object_seeds3-7/worker/planner_memory.py',
                          ROOT / 'scheme5/planner.py']},
                'weights_sha256': checkpoint_digests(reference),
                'runtimes': runtimes(REPRO, reference['runtime_settings'])
            }
            if args.resume:
                if read(output / 'protocol.json') != protocol:
                    raise RuntimeError('Current inputs or software differ from the saved protocol')
                updating_archive = True
            else:
                save(output / 'protocol.json', protocol)
            if memory_hash:
                source = Path(env.get('FUSION_BANK') or env['RSI_MEMORY_SNAPSHOT'])
                shutil.copyfile(source, output / source.name)
            for i in range(1, args.repeats + 1):
                archive = output / f'run-{i}'
                if archive.exists():
                    try:
                        episode_evidence(archive)
                        if read(archive / 'protocol.json') != protocol:
                            raise ValueError('Archived run has different protocol')
                    except (ValueError, KeyError, OSError) as exc:
                        # Preserve the raw attempt, including infrastructure failures.
                        if not args.resume:
                            raise
                        archive.rename(output / f'incomplete-{i}-{uuid.uuid4().hex}')
                        print(f'Preserved incomplete attempt {i}: {exc}', flush=True)
                if not archive.exists():
                    await_release(args.gpu, 'pi05' if args.arm == 1 else 'qwen', 120)
                    run_once(args, staging, archive, i, protocol, env, (scene_lock, gpu_lock))
                episode_evidence(archive)
                status['completed'] = i
                save(output / 'status.json', status)
                if i > 1:
                    report = output / f'comparison-{i}.json'
                    code = subprocess.call([sys.executable, str(HERE / 'compare.py'), str(output / 'run-1'),
                                            str(archive), '--output', str(report)])
                    if code:
                        raise RuntimeError(f'Independent runs did not pass strict verification: {report}')
            status.update(status='complete', verified=args.repeats >= 2)
        except BaseException as exc:
            status.update(status='unverified', reason=str(exc))
            raise
        finally:
            if updating_archive:
                save(output / 'status.json', status)


if __name__ == '__main__':
    def interrupted(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    main()
