"""Keep the Harness policy's RNG stream while releasing its GPU between primitives."""

import argparse
import logging
from multiprocessing import Pipe
from multiprocessing.connection import Connection
import os
from pathlib import Path
import pickle
import random
import subprocess
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "RPent"))
from rpent.utils.rpc import RpcFacade


def rng_snapshot():
    import numpy as np
    import torch

    return pickle.dumps((
        random.getstate(), np.random.get_state(), torch.get_rng_state().numpy().tobytes(),
        [state.numpy().tobytes() for state in torch.cuda.get_rng_state_all()],
    ))


def restore_rng(snapshot):
    import numpy as np
    import torch

    python_state, numpy_state, cpu, cuda = pickle.loads(snapshot)
    random.setstate(python_state)
    np.random.set_state(numpy_state)
    torch.set_rng_state(torch.frombuffer(bytearray(cpu), dtype=torch.uint8))
    torch.cuda.set_rng_state_all([torch.frombuffer(bytearray(s), dtype=torch.uint8) for s in cuda])


def worker(fd, model_path):
    from robots.libero.vla_server import VLAFacade

    with Connection(fd) as channel:
        policy = VLAFacade(model_path)
        snapshot = channel.recv()
        if snapshot is not None:
            restore_rng(snapshot)
        while True:
            message = channel.recv()
            if message is None:
                channel.send(rng_snapshot())
                return
            args, kwargs = message
            channel.send(policy.predict(*args, **kwargs))


class OnDemandVLA(RpcFacade):
    def __init__(self, model_path, idle_seconds=25):
        super().__init__()
        self.model_path = model_path
        self.idle_seconds = idle_seconds
        self.snapshot = None
        self.process = None
        self.channel = None
        self.timer = None
        self.lock = threading.Lock()

    def _start(self):
        self.channel, child = Pipe()
        with child:
            self.process = subprocess.Popen(
                [sys.executable, "-u", __file__, "--worker", str(child.fileno()), self.model_path],
                pass_fds=(child.fileno(),),
            )
        self.channel.send(self.snapshot)

    def _worker_failed(self):
        # run_one monitors the RPC service PID. Propagate a lost worker
        # even if the planner happens to be using another tool at the time.
        try:
            code = self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            code = self.process.wait()
        logging.error("Pi0.5 worker exited unexpectedly (return code %s)", code)
        os._exit(128 - code if code < 0 else code or 1)

    def _unload(self):
        try:
            self.channel.send(None)
            self.snapshot = self.channel.recv()
        except (EOFError, OSError):
            self._worker_failed()
        if self.process.wait() != 0:
            self._worker_failed()
        self.channel.close()
        self.channel = None
        self.process = None
        logging.info("Pi0.5 worker released the GPU")

    def _on_idle(self):
        with self.lock:
            if self.timer is threading.current_thread():
                self._unload()
                self.timer = None

    def _dispatch(self, method, args, kwargs):
        if method != "predict":
            raise ValueError(f"unknown RPC method: {method!r}")
        with self.lock:
            if self.timer is not None:
                self.timer.cancel()
            try:
                if self.process is None:
                    self._start()
                self.channel.send((args, kwargs))
                result = self.channel.recv()
            except (EOFError, OSError):
                if self.process is not None:
                    self._worker_failed()
                raise
            self.timer = threading.Timer(self.idle_seconds, self._on_idle)
            self.timer.daemon = True
            self.timer.start()
            return result

    def close(self):
        with self.lock:
            if self.timer is not None:
                self.timer.cancel()
                self.timer = None
            if self.process is not None:
                self._unload()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    if sys.argv[1:2] == ["--worker"]:
        worker(int(sys.argv[2]), sys.argv[3])
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--model-path", required=True)
        parser.add_argument("--transport", choices=["http", "socket"], default="http")
        parser.add_argument("--host", default="127.0.0.1")
        parser.add_argument("--port", type=int, default=0)
        parser.add_argument("--parent-watch", action="store_true")
        args = parser.parse_args()
        facade = OnDemandVLA(args.model_path)
        try:
            facade.serve(transport=args.transport, host=args.host, port=args.port,
                         parent_watch=args.parent_watch)
        finally:
            facade.close()
