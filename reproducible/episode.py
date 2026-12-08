"""Select the frozen rollout implementation and install the seeded Qwen transport."""
import os
from pathlib import Path
import signal
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPRO = ROOT / 'Harness VLA/context_limit_retry/reproduction'
sys.path.insert(0, str(REPRO))
import run_one


def run_planner():
    import qwen_seed
    import run_qwen

    arm = int(os.environ['RSIVLA_ARM'])
    if arm in (3, 4):
        sys.path.insert(0, str(ROOT / 'object_lan_object_seeds3-7/worker'))
        from planner_memory import MemoryQwenLoop
        run_qwen.LocalQwenLoop = MemoryQwenLoop
    elif arm == 5:
        sys.path.insert(0, str(ROOT / 'scheme5'))
        from planner import MemoryQwenLoop
        run_qwen.LocalQwenLoop = MemoryQwenLoop

    run_qwen.http_rpc.HttpRpcClient = run_qwen.ModelRpcClient
    qwen_seed.install_planner(run_qwen, base_seed=int(os.environ['RSIVLA_MASTER']),
                              suite=os.environ['SUITE'], task=int(os.environ['TASK']),
                              scene_seed=int(os.environ['SEED']),
                              journal=Path(os.environ['RSIVLA_EPISODE']) / 'qwen_requests.jsonl')
    run_qwen.cli.build_planner = run_qwen.build_local_planner
    return run_qwen.cli.main()


def run_episode():
    launch = run_one.run_planner

    def select(command, *args, **kwargs):
        if Path(command[2]).name == 'run_qwen.py':
            command = [*command[:2], str(Path(__file__).resolve()), 'planner', *command[3:]]
        return launch(command, *args, **kwargs)

    with patch.object(run_one, 'run_planner', select):
        return run_one.main()


if __name__ == '__main__':
    def interrupted(signum, frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupted)
    if sys.argv[1:2] == ['planner']:
        del sys.argv[1]
        raise SystemExit(run_planner())
    raise SystemExit(run_episode())
