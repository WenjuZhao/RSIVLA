"""Limit planner text tools to the reference corpus and its own episode artifacts."""

import os
from pathlib import Path
import re

from rpent.tools import common
from rpent.tools.toolkit import readonly
from rpent.utils.config import get_repo_root
from rpent.utils.logging import get_output_dir


def install_episode_file_tools(toolkit):
    repo = get_repo_root()
    output = Path(get_output_dir()).resolve()
    memory = (repo / "resources/libero").resolve(strict=True)
    guides = (repo / "robots/libero/guides").resolve(strict=True)
    tag = f"{os.environ['SUITE'].removeprefix('libero_')}_t{int(os.environ['TASK'])}_s{int(os.environ['SEED'])}"
    writable = {output / f"{tag}.json", output / f"recipe_{tag}.jsonl"}

    def observation(path):
        if not path.is_relative_to(output) or path == output:
            return False
        name = path.relative_to(output).parts[0]
        return bool(re.fullmatch(r"(?:agentview|wrist)(?:_[a-z_]+)?\.(?:json|png|npz)|segment_(?:overlay_)?\d+\.(?:json|png)", name))

    def reference(path):
        return path.is_relative_to(memory) or path.is_relative_to(guides)

    @readonly
    def read_text_file(path, max_chars=40000):
        resolved = (repo / path).resolve()
        if reference(resolved) or resolved in writable or observation(resolved):
            return common.read_text_file(path, max_chars)
        return {"error": "Read the reference memory, LIBERO guides, or observations and reports from this episode."}

    @readonly
    def write_text_file(path, content):
        requested = repo / path
        if requested.is_symlink() or requested.resolve() not in writable:
            return {"error": "Write to the audit or recipe path provided in the episode prompt."}
        return common.write_text_file(path, content)

    @readonly
    def list_dir(path=""):
        resolved = (repo / path).resolve() if path else output
        if reference(resolved) or observation(resolved):
            return common.list_dir(path)
        if resolved == output:
            names = sorted(p.name for p in output.iterdir() if observation(p.resolve()) or p.resolve() in writable)
            return {"path": str(output), "count": len(names), "files": names}
        return {"error": "List the reference memory, LIBERO guides, or this episode's artifacts."}

    handlers = {f.__name__: f for f in (read_text_file, write_text_file, list_dir)}
    for spec in common.TOOLS_SPEC:
        if spec["name"] in handlers:
            toolkit.add_tool(spec["name"], spec, handlers[spec["name"]])
