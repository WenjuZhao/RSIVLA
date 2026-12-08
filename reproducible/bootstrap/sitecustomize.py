"""Activate only inside the opt-in reproducible evaluation subprocess tree."""
import os

if "RSIVLA_RUNTIME_CASE" in os.environ:
    try:
        from reproducible.runtime_seed import bootstrap
        bootstrap()
    except Exception:
        # Python's site module otherwise logs and suppresses initialization
        # errors. An unseeded rollout must not be accepted as reproducible.
        import traceback
        traceback.print_exc()
        os._exit(78)
