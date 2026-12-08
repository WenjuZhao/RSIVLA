"""Seed the real LIBERO and inference subprocesses of a reproducible rollout."""
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile


def configure_environment(master_seed, suite, task, scene_seed, audit_dir):
    """Return environment overrides for run_one and its freshly exec'd children."""
    here = Path(__file__).resolve().parent
    entry = [str(here / "bootstrap"), str(here.parent)]
    inherited = os.environ.get("PYTHONPATH")
    if inherited:
        entry.append(inherited)
    return {
        "RSIVLA_RUNTIME_CASE": json.dumps([int(master_seed), suite, int(task), int(scene_seed)]),
        "RSIVLA_RUNTIME_AUDIT": str(Path(audit_dir).resolve()),
        "PYTHONPATH": os.pathsep.join(entry),
        "PYTHONHASHSEED": "0",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
    }


def _role_seed(role):
    case = json.loads(os.environ["RSIVLA_RUNTIME_CASE"])
    key = json.dumps(["rsivla-physics-v1", *case, role], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big")


def _record_seed(role):
    import numpy as np
    import torch

    seed = _role_seed(role)
    random.seed(seed)
    np.random.seed(seed)
    if role in {"sim", "sim_worker"}:
        # run_sim selects EGL and hides CUDA from RLinf just after startup.
        # Seed only the CPU generator; never initialize a GPU context here.
        torch.default_generator.manual_seed(seed)
    else:
        torch.manual_seed(seed)  # Includes all visible CUDA generators.
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    directory = Path(os.environ["RSIVLA_RUNTIME_AUDIT"])
    directory.mkdir(parents=True, exist_ok=True)
    record = dict(role=role, seed=seed, python=sys.version.split()[0],
                  numpy=np.__version__, torch=torch.__version__,
                  deterministic_algorithms=torch.are_deterministic_algorithms_enabled())
    # Across cold worker reloads the same seed is applied before construction.
    # OnDemandVLA then restores its saved RNG state and resumes its stream.
    with tempfile.NamedTemporaryFile("w", dir=directory, delete=False) as f:
        json.dump(record, f, sort_keys=True)
        f.write("\n")
    Path(f.name).replace(directory / f"{role}.seed.json")


def _install_rpc_trace(role, method_name):
    """Observe inputs and returned action chunks / segmentations at the RPC boundary."""
    # start_vla.sh runs in RPent, but an exec'd script's directory is not
    # necessarily RPent while Python is importing sitecustomize.
    repo = Path(__file__).resolve().parents[1] / "Harness VLA" / "RPent"
    sys.path.insert(0, str(repo))
    try:
        from rpent.utils.rpc import RpcFacade
    finally:
        sys.path.pop(0)
    original_serve = RpcFacade.serve

    def digest(value):
        payload = json.dumps(value, ensure_ascii=False, allow_nan=False,
                             sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(payload).hexdigest()

    def serve(facade, *args, **kwargs):
        dispatch = facade._dispatch
        directory = Path(os.environ["RSIVLA_RUNTIME_AUDIT"])
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / f"{role}.calls.jsonl").open("x", buffering=1) as trace:
            index = 0

            def audited(method, args, kwargs):
                nonlocal index
                result = dispatch(method, args, kwargs)
                if method == method_name:
                    event = dict(index=index, input_sha256=digest([args, kwargs]),
                                 output_sha256=digest(result))
                    trace.write(json.dumps(event) + "\n")
                    index += 1
                return result

            facade._dispatch = audited  # HttpRpcServer serializes non-health dispatch.
            return original_serve(facade, *args, **kwargs)

    RpcFacade.serve = serve


def bootstrap():
    """Recognize the exact launch modes, including cold workers and sim spawn."""
    args = sys.argv
    executable = Path(args[0]).name
    if executable == "run_sim.py":
        os.environ["RSIVLA_SIM_CHILDREN"] = "1"
        _record_seed("sim")
    elif os.environ.get("RSIVLA_SIM_CHILDREN") and "--multiprocessing-fork" in args:
        _record_seed("sim_worker")
    elif executable == "run_vla_ondemand.py":
        if "--worker" in args:
            _record_seed("pi05")
        else:
            _install_rpc_trace("pi05", "predict")
    elif executable == "ondemand_sam3.py":
        if "--segment" in args:
            _record_seed("sam3")
        else:
            _install_rpc_trace("sam3", "segment")
    elif "-m" in sys.orig_argv and sys.orig_argv[sys.orig_argv.index("-m") + 1] == "robots.libero.vla_server":
        _record_seed("pi05")
        _install_rpc_trace("pi05", "predict")
