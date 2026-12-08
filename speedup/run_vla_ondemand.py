"""Reuse a pristine CPU copy of π0.5 between the original disposable GPU workers."""
import argparse
import fcntl
import importlib.util
import logging
from multiprocessing import Pipe
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parents[1] / 'Harness VLA/reproduction/run_vla_ondemand.py'
spec = importlib.util.spec_from_file_location('_original_vla_ondemand', SOURCE)
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)


def snapshot_headroom():
    """Available host RAM bounded by each visible memory-controller ancestor."""
    with open('/proc/meminfo') as info:
        available = next(int(line.split()[1]) * 1024 for line in info if line.startswith('MemAvailable:'))
    # Account for parent quotas as well as the process's leaf cgroup. A mount
    # rooted at a container's own cgroup may show the limit at its root.
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        _, controllers, group = line.split(':', 2)
        if not controllers:
            root = Path('/sys/fs/cgroup')
            limits, usage = ('memory.max', 'memory.high'), 'memory.current'
        elif 'memory' in controllers.split(','):
            root = Path('/sys/fs/cgroup/memory')
            limits, usage = ('memory.limit_in_bytes',), 'memory.usage_in_bytes'
        else:
            continue
        directory = root / group.lstrip('/')
        while directory.is_relative_to(root):
            for name in limits:
                limit = directory / name
                if limit.is_file():
                    cap = limit.read_text().strip()
                    if cap != 'max':
                        available = min(available, int(cap) - int((directory / usage).read_text()))
            directory = directory.parent
    return available


def save_snapshot(path, model, torch):
    import cloudpickle
    import numpy as np

    tensors = (*model.parameters(), *model.buffers())
    storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}
    size = sum(storages.values())
    if snapshot_headroom() < size + max(size // 4, 1024**3):
        logging.info('CPU policy snapshot skipped: insufficient host memory headroom')
        return
    # Snapshotting is incidental to the first call. Keep every generator in
    # its exact post-construction state even if serialization invokes a hook.
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        torch.save((model, torch.get_float32_matmul_precision()), path, pickle_module=cloudpickle)
    finally:
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.set_rng_state(rng[2])
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)


def model_factory(fd, factory):
    """The trusted archive only exists inside this episode's inherited memfd."""
    import torch

    def build(*args, **kwargs):
        path = f'/proc/self/fd/{fd}'
        sealed = fcntl.fcntl(fd, fcntl.F_GET_SEALS) & fcntl.F_SEAL_WRITE
        if sealed and os.fstat(fd).st_size:
            start = time.monotonic()
            try:
                model, precision = torch.load(path, mmap=True, map_location='cpu', weights_only=False)
            except Exception:
                logging.exception('CPU policy restore failed; loading the original checkpoint')
            else:
                # The original OpenPI constructor also sets process-level matmul precision.
                torch.set_float32_matmul_precision(precision)
                logging.info('Restored pristine CPU policy in %.2fs', time.monotonic() - start)
                return model

        model = factory(*args, **kwargs)
        if not sealed:
            start = time.monotonic()
            try:
                # Before .cuda() and the first inference, including nonpersistent
                # buffers, aliasing, tokenizer and preprocessing / output transforms.
                save_snapshot(path, model, torch)
                if os.fstat(fd).st_size:
                    logging.info('Saved pristine CPU policy (%d bytes) in %.2fs',
                                 os.fstat(fd).st_size, time.monotonic() - start)
            except Exception:
                os.ftruncate(fd, 0)
                logging.exception('CPU policy snapshot unavailable; using ordinary cold reloads')
            fcntl.fcntl(fd, fcntl.F_ADD_SEALS,
                        fcntl.F_SEAL_SEAL | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW | fcntl.F_SEAL_WRITE)
        return model

    return build


class OnDemandVLA(baseline.OnDemandVLA):
    def __init__(self, path):
        super().__init__(path)
        self.model_fd = os.memfd_create('rsivla-initial-policy', os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)

    def _start(self):
        # A fresh process (including a fresh CUDA context) for each burst. The
        # original idle timer snapshots RNG and waits for the GPU worker to exit.
        self.channel, child = Pipe()
        with child:
            self.process = subprocess.Popen(
                [sys.executable, '-u', __file__, '--worker', str(child.fileno()), self.model_path,
                 str(self.model_fd)], pass_fds=(child.fileno(), self.model_fd))
        self.channel.send(self.snapshot)

    def close(self):
        try:
            super().close()
        finally:
            os.close(self.model_fd)


def main():
    logging.basicConfig(level=logging.INFO)
    if sys.argv[1:2] == ['--worker']:
        # Use exactly the configuration, CUDA movement, input processing and RNG
        # recovery from the stock facade and worker loop.
        from robots.libero import vla_server  # initializes RLinf's import path
        from rlinf.models.embodiment import openpi

        fd, model_path, model_fd = sys.argv[2:]
        with patch.object(openpi, 'get_model', model_factory(int(model_fd), openpi.get_model)):
            baseline.worker(int(fd), model_path)
        return

    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--transport', choices=['http', 'socket'], default='http')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--parent-watch', action='store_true')
    args = parser.parse_args()
    facade = OnDemandVLA(args.model_path)
    try:
        facade.serve(transport=args.transport, host=args.host, port=args.port,
                     parent_watch=args.parent_watch)
    finally:
        facade.close()


if __name__ == '__main__':
    main()
