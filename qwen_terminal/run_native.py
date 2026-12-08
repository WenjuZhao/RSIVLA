"""Run the accelerated, seeded Qwen evaluation until first native task success."""
import argparse
import hashlib
from pathlib import Path
import signal
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def native_manifest():
    return {'policy': 'single_physical_tool_native_success_v1',
            'sha256': {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                       for name in ('run_native.py', 'episode.py', 'native_stop.py')}}


def main():
    sys.path[:0] = [str(HERE.parent / 'speedup'), str(HERE.parent)]
    import run_fast
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--arm', type=int, choices=(2, 3, 4, 5), required=True)
    parser.add_argument('--against')
    if not any(opt in sys.argv[1:] for opt in ('-h', '--help')):
        args, _ = parser.parse_known_args()
        if args.against:
            parser.error('Use qwen_terminal/verify.py for comparisons across termination protocols.')

    frozen = run_fast.baseline
    original_runtimes = frozen.runtimes
    original_run = frozen.run_once

    def runtimes(repro, settings):
        return {**original_runtimes(repro, settings), 'native_stop': native_manifest()}

    def run_once(*args, **kwargs):
        # Only the child entry point comes from this adapter. The outer launcher
        # still inventories every frozen source and validates the original protocol.
        with patch.object(frozen, 'HERE', HERE):
            return original_run(*args, **kwargs)

    with patch.object(frozen, 'run_once', run_once), patch.object(frozen, 'runtimes', runtimes):
        run_fast.main()


if __name__ == '__main__':
    def interrupted(signum, frame):
        raise SystemExit(128 + signum)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupted)
    main()
