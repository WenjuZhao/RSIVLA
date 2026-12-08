"""Rebuild the LIBERO-Pro and SAM3 overlays on this workstation. Use --check for a read-only audit."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from importlib.metadata import distributions


HERE = Path(__file__).resolve().parent
REPO = HERE.parent / "RPent"
VLA_TRA = Path("/home/wjzh/project/VLA_Tra")
BASE_POLICY = VLA_TRA / ".venvs/motionvla-pi0"
BASE_SIM = VLA_TRA / ".venvs/motionvla-sim"
UV = VLA_TRA / ".runtime/hime-tools/bin/uv"
SITE = Path("lib/python3.11/site-packages")
DATA = Path("/disk1/wjzh/LLMDM")
PRO = DATA / "datasets/LIBERO-Pro"
MEMORY = DATA / "datasets/RPent-memory/551fc3157b3e56b40a3d3a3b4c7ff81721ebe89b/libero"
VOCAB_URL = "https://raw.githubusercontent.com/facebookresearch/sam3/main/sam3/assets/bpe_simple_vocab_16e6.txt.gz"
VOCAB_SHA = "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a"


def require(path):
    if not path.exists():
        raise SystemExit(f"Missing prerequisite: {path}")


def normalized(name):
    return re.sub(r"[-_.]+", "-", name.lower())


def prepare_env(path, base, requirements, options, check):
    python = path / "bin/python"
    if not python.is_file():
        if check:
            raise SystemExit(f"Missing interpreter: {python}")
        subprocess.run([base / "bin/python", "-m", "venv", *options, path], check=True)
    installed = {normalized(d.name): d.version for d in distributions(path=[str(path / SITE)])}
    missing = []
    for pin in requirements.read_text().splitlines():
        name, version = pin.split("==")
        if installed.get(normalized(name)) != version:
            missing.append(pin)
    if missing:
        if check:
            raise SystemExit(f"{path}: missing or different versions: {', '.join(missing)}")
        # Only install the local overlay. Torch and supporting libraries are supplied by the existing bases.
        cache = os.environ.get("UV_CACHE_DIR", str(Path(tempfile.gettempdir()) / "rsivla-uv"))
        subprocess.run([UV, "pip", "install", "--cache-dir", cache, "--python", python,
                        "--no-deps", "--reinstall", *missing], check=True)


def ensure_text(path, text, check):
    if path.exists():
        if path.read_text() != text:
            raise SystemExit(f"Existing configuration differs: {path}")
    elif check:
        raise SystemExit(f"Missing configuration: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def ensure_link(path, target, check):
    if path.exists() or path.is_symlink():
        if path.resolve() != target.resolve():
            raise SystemExit(f"Existing path points elsewhere: {path}")
    elif check:
        raise SystemExit(f"Missing link: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(target, target_is_directory=True)


def tokenizer(path, check):
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != VOCAB_SHA:
            raise SystemExit(f"Unexpected SAM3 vocabulary hash: {path}")
    elif check:
        raise SystemExit(f"Missing SAM3 vocabulary: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent) as download:
            subprocess.run(["curl", "-fsSL", VOCAB_URL, "-o", download.name], check=True)
            if hashlib.sha256(download.read()).hexdigest() != VOCAB_SHA:
                raise SystemExit("Downloaded SAM3 vocabulary hash does not match")
            os.link(download.name, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check installed files without changing them.")
    args = parser.parse_args()
    for path in (UV, BASE_POLICY / "bin/python", BASE_SIM / SITE, PRO / "assets", MEMORY / "memory/MEMORY.md",
                 DATA / "models/sam3/sam3.pt", Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")):
        require(path)
    sim = HERE / ".venv"
    sam = HERE / ".venv-sam3"
    prepare_env(sim, BASE_SIM, HERE / "requirements-sim.txt", ["--without-pip"], args.check)
    prepare_env(sam, BASE_POLICY, HERE / "requirements-sam3.txt", ["--system-site-packages"], args.check)
    ensure_text(sim / SITE / "base-simulation.pth", f"{BASE_SIM / SITE}\n{BASE_POLICY / SITE}\n", args.check)
    native = sim / SITE / "liberopro/liberopro"
    require(native / "bddl_files")
    require(native / "init_files")
    ensure_link(native / "assets", PRO / "assets", args.check)
    ensure_link(REPO / "resources/libero", MEMORY, args.check)
    config = {
        "benchmark_root": str(native), "bddl_files": str(native / "bddl_files"),
        "init_states": str(native / "init_files"), "datasets": str(PRO), "assets": str(PRO / "assets"),
    }
    ensure_text(HERE / ".sim-config/config.yaml", json.dumps(config, indent=2) + "\n", args.check)
    tokenizer(sam / SITE / "assets/bpe_simple_vocab_16e6.txt.gz", args.check)
    print("LIBERO-Pro and SAM3 local environments verified.")


if __name__ == "__main__":
    main()
