"""Score a fusion rollout, then let its Qwen worker review the same trajectory twice."""

import os
from pathlib import Path
import signal
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from six_arm_self.review import reflect_on_rollout  # noqa: E402
from qwen_terminal import episode as native  # noqa: E402


def main():
    if os.environ["RSIVLA_ARM"] != "6":
        raise ValueError("Expected the fusion evaluation arm")
    if sys.argv[1:2] == ["planner"]:
        from six_arm_self import planner

        # Use the same frozen transport and native terminal predicate as the other Qwen arms.
        import run_qwen
        from reproducible import qwen_seed
        from qwen_terminal.native_stop import native_stop

        run_qwen.LocalQwenLoop = planner.MemoryQwenLoop
        run_qwen.http_rpc.HttpRpcClient = run_qwen.ModelRpcClient
        qwen_seed.install_planner(
            run_qwen,
            base_seed=int(os.environ["RSIVLA_MASTER"]),
            suite=os.environ["SUITE"],
            task=int(os.environ["TASK"]),
            scene_seed=int(os.environ["SEED"]),
            journal=Path(os.environ["RSIVLA_EPISODE"]) / "qwen_requests.jsonl",
        )
        run_qwen.cli.build_planner = run_qwen.build_local_planner
        del sys.argv[1]
        with native_stop(run_qwen.api_loop):
            return run_qwen.cli.main()

    services = native.frozen.run_one
    wait, stop_all = services.wait_for_qwen, services.stop_services
    qwen, endpoint = None, None

    def remember_server(url, process, watched):
        nonlocal qwen, endpoint
        if process is None:
            raise ValueError("Fusion must own its Qwen worker")
        qwen, endpoint = process, url
        return wait(url, process, watched)

    def release_rollout_services(processes):
        stop_all([process for process in processes if process is not qwen])

    try:
        with (
            patch.object(services, "wait_for_qwen", remember_server),
            patch.object(services, "stop_services", release_rollout_services),
            patch.object(native.frozen, "__file__", __file__),
        ):
            # The frozen launcher uses its own filename to spawn its planner.
            code = native.frozen.run_episode()
        if code in (0, 1):
            reflect_on_rollout(Path(os.environ["RSIVLA_EPISODE"]), endpoint, int(os.environ["RSIVLA_MASTER"]))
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
