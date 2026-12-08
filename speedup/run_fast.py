"""Run the frozen evaluation with faster weight verification and optional π0.5 loading."""
import argparse
from pathlib import Path
import os
import signal
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / 'reproducible'), str(ROOT)]
import run as baseline
from preflight_cache import cached_checkpoint_digests
from verify import adapter_manifest, compare_original, write_report


def main():
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument('--against', type=Path, help='Compare to an existing reference archive')
    options.add_argument('--preflight-only', action='store_true', help='Use only the weight digest cache')
    extra, remaining = options.parse_known_args()
    forwarding = argparse.ArgumentParser(add_help=False)
    forwarding.add_argument('--output', type=Path)
    forwarding.add_argument('--arm', type=int)
    forwarded, _ = forwarding.parse_known_args(remaining)
    if any(x in remaining for x in ('-h', '--help')):
        options.print_help()
    policy = forwarded.arm in (2, 3, 4, 5) and not extra.preflight_only
    inventory = baseline.runtimes
    original_snapshot = baseline.snapshot

    def runtimes(repro, settings):
        return {**inventory(repro, settings), 'performance_adapter': adapter_manifest(policy)}

    def snapshot(args, staging, known):
        env, memory_hash = original_snapshot(args, staging, known)
        if policy:
            original = os.environ.get('VLA_PYTHON') or '/home/wjzh/project/VLA_Tra/.venvs/hime-pi05/bin/python'
            env.update(VLA_PYTHON=str(HERE / 'vla-python.sh'), RSIVLA_REAL_VLA_PYTHON=original)
        return env, memory_hash

    with (patch.object(sys, 'argv', [sys.argv[0], *remaining]),
          patch.object(baseline, 'checkpoint_digests', cached_checkpoint_digests),
          patch.object(baseline, 'runtimes', runtimes),
          patch.object(baseline, 'snapshot', snapshot)):
        baseline.main()
    if extra.against:
        try:
            report = compare_original(extra.against.resolve(), forwarded.output.resolve())
        except (ValueError, OSError, KeyError, TypeError) as exc:
            report = {'status': 'unverified', 'reason': str(exc)}
        write_report(forwarded.output.resolve() / 'against-original.json', report)
        if report['status'] != 'match':
            raise SystemExit(1)


if __name__ == '__main__':
    def stop(signum, frame):
        raise SystemExit(128 + signum)
    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, stop)
    main()
