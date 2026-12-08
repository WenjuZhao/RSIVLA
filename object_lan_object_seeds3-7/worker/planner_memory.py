"""Supply this scheme's committed prior memory to the reactive Qwen planner."""

import hashlib
import os
from pathlib import Path
import sys

REACTIVE = Path("/home/wjzh/project/RSIVLA/Harness VLA/context_limit_retry/reproduction")
sys.path.insert(0, str(REACTIVE))
import run_qwen


class MemoryQwenLoop(run_qwen.LocalQwenLoop):
    def solve(self, *, user_message, **kwargs):
        snapshot = Path(os.environ["RSI_MEMORY_SNAPSHOT"]).read_bytes()
        if hashlib.sha256(snapshot).hexdigest() != os.environ["RSI_MEMORY_SHA256"]:
            raise ValueError("Episode memory changed after the runner committed it.")
        memory = snapshot.decode("utf-8")
        if memory.strip():
            user_message += ("\n\nPrior reflections from this evaluation arm\n"
                             "Use relevant lessons and check their assumptions against current observations.\n\n"
                             + memory)
        return super().solve(user_message=user_message, **kwargs)


if __name__ == "__main__":
    # The original factory instantiates this class in the planner subprocess.
    run_qwen.LocalQwenLoop = MemoryQwenLoop
    run_qwen.http_rpc.HttpRpcClient = run_qwen.ModelRpcClient
    run_qwen.cli.build_planner = run_qwen.build_local_planner
    raise SystemExit(run_qwen.cli.main())
