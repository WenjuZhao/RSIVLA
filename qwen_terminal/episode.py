"""Run the frozen launcher and apply the end condition in its planner subprocess."""
from pathlib import Path
import signal
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'reproducible'), str(HERE.parent)]
from reproducible import episode as frozen


def main():
    if sys.argv[1:2] == ['planner']:
        del sys.argv[1]
        import run_qwen
        from qwen_terminal.native_stop import native_stop

        with native_stop(run_qwen.api_loop):
            return frozen.run_planner()
    # The frozen launcher uses its own file as the entry for its planner child.
    with patch.object(frozen, '__file__', __file__):
        return frozen.run_episode()


if __name__ == '__main__':
    def interrupted(signum, frame):
        raise SystemExit(128 + signum)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupted)
    raise SystemExit(main())
