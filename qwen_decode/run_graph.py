"""Run the speedup harness with a single-token Qwen decode CUDA graph."""
import argparse
import hashlib
import os
from pathlib import Path
import signal
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'speedup'))
import run_fast


def graph_manifest():
    return {
        'mode': 'FULL_DECODE_ONLY', 'compile': False, 'capture_sizes': [1],
        'sha256': {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                   for name in ('run_graph.py', 'runtime/bin/vllm')},
    }


def main():
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument('--arm', type=int)
    options.add_argument('--against', type=Path)
    args, _ = options.parse_known_args()
    if args.against or args.arm == 1:
        options.error('Use a Qwen arm (2–5) and run compare_graph.py separately for the eager comparison.')
    baseline = run_fast.baseline
    baseline_snapshot = baseline.snapshot
    baseline_runtimes = baseline.runtimes

    def snapshot(arguments, staging, known):
        env, memory = baseline_snapshot(arguments, staging, known)
        real_runtime = os.environ.get('QWEN_RUNTIME') or '/disk1/wjzh/LLMDM/runtimes/qwen38-vllm0191'
        return {**env, 'QWEN_RUNTIME': str(HERE / 'runtime'), 'RSIVLA_QWEN_REAL_RUNTIME': real_runtime,
                'QWEN_CACHE': os.environ.get('QWEN_CACHE') or str(Path(real_runtime) / 'cache')}, memory

    def runtimes(repro, settings):
        return {**baseline_runtimes(repro, settings), 'qwen_decode': graph_manifest()}

    with patch.object(baseline, 'snapshot', snapshot), patch.object(baseline, 'runtimes', runtimes):
        run_fast.main()


if __name__ == '__main__':
    def stop(signum, frame):
        raise SystemExit(128 + signum)
    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, stop)
    main()
