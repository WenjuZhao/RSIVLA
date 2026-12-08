"""Resume the online campaign and retry transient archive free-space probe failures."""

import argparse
import errno
from functools import partial
from pathlib import Path
import shutil
import signal
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import run_online


def disk_usage(path, *, archives):
    if Path(path) != archives:
        return shutil.disk_usage(path)

    delay = 5
    retries = 0
    while True:
        try:
            usage = shutil.disk_usage(path)
        except OSError as error:
            if error.errno not in (errno.EIO, errno.ESTALE, errno.ETIMEDOUT):
                raise
            retries += 1
            print(
                run_online.base.paired.utc_now(),
                f"Archive free-space check failed ({error}); retrying in {delay}s",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)
            delay = min(delay * 2, 60)
        else:
            if retries:
                print(run_online.base.paired.utc_now(), "Archive free-space check recovered", flush=True)
            return usage


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("--archives", required=True, type=Path)
    parser.add_argument("--resume", action="store_true", required=True)
    args, _ = parser.parse_known_args()
    probe = partial(disk_usage, archives=args.archives.resolve())
    # Only the coordinator's polling loop uses this binding. Workers retain their normal I/O paths.
    with patch.object(run_online, "shutil", SimpleNamespace(disk_usage=probe)):
        run_online.main()


if __name__ == "__main__":

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    main()
