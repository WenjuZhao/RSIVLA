"""Serve SAM3 requests on CPU and release the GPU after each segmentation."""

import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from rpent.utils.rpc import RpcFacade, make_error_response


class OnDemandSam3(RpcFacade):
    def _dispatch(self, method, args, kwargs):
        if method != "segment":
            raise ValueError(f"unknown RPC method: {method!r}")
        # Model libraries also write to stdout. Use a dedicated descriptor
        # for the RPC payload and let diagnostic output reach the service log.
        with tempfile.TemporaryFile() as reply:
            worker = subprocess.run(
                [sys.executable, "-u", __file__, "--segment", str(reply.fileno())],
                input=json.dumps([args, kwargs]).encode(),
                pass_fds=(reply.fileno(),),
            )
            if worker.returncode != 0:
                # A lost worker or a failed model load is a service failure.
                # Let the episode supervisor record it and stop the episode.
                logging.error("SAM3 worker exited with code %s", worker.returncode)
                if worker.returncode < 0:
                    os.kill(os.getpid(), -worker.returncode)
                os._exit(1)
            reply.seek(0)
            payload = json.load(reply)
        if not payload["ok"]:
            logging.error("%s", payload["traceback"])
            raise RuntimeError(payload["error"])
        return payload["result"]


def segment_once(reply_fd):
    from robots.libero.sam3_server import Sam3Engine, Sam3Facade

    args, kwargs = json.load(sys.stdin)
    facade = Sam3Facade(Sam3Engine.load(os.environ["SAM3_CHECKPOINT_PATH"]))
    try:
        result = facade.segment(*args, **kwargs)
    except (TypeError, ValueError) as exc:
        # Invalid prompts or images are RPC errors. CUDA OOM, allocation
        # failures and other runtime faults must reach the episode supervisor.
        payload = make_error_response(exc)
    else:
        payload = {"ok": True, "result": result}
    with os.fdopen(reply_fd, "w") as reply:
        json.dump(payload, reply)


def main():
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    if sys.argv[1:2] == ["--segment"]:
        segment_once(int(sys.argv[2]))
        return

    from robots.libero.sam3_server import _build_argparser

    args = _build_argparser().parse_args()
    if args.cuda_device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda_device)
    checkpoint = Path(os.environ["SAM3_CHECKPOINT_PATH"]).expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"SAM3 checkpoint not found: {checkpoint}")
    OnDemandSam3().serve(transport=args.transport, host=args.host, port=args.port,
                         parent_watch=args.parent_watch)


if __name__ == "__main__":
    main()
