"""Fingerprint weights, runtime package inventories and the physical device for a rerun."""
import hashlib
import os
from pathlib import Path
import subprocess


def file_sha(path):
    with path.open('rb') as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            digest.update(block)
        return digest.hexdigest()


def checkpoint_digests(protocol):
    return {key: {str(p.relative_to(root) if root.is_dir() else p.name): file_sha(p)
                  for p in (sorted(q for q in root.rglob('*') if q.is_file()) if root.is_dir() else [root])}
            for key, spec in protocol['checkpoints'].items() for root in [Path(spec['path'])]}


def gpu_info(index):
    cols = ('uuid', 'name', 'driver_version', 'compute_cap', 'memory.total')
    raw = subprocess.check_output(['nvidia-smi', '-i', str(index), '--query-gpu=' + ','.join(cols),
                                   '--format=csv,noheader,nounits'], text=True)
    return dict(zip(cols, [s.strip() for s in raw.strip().split(',')], strict=True))


def runtimes(repro, settings):
    # Installed distribution RECORD files bind package builds in addition to versions.
    import json
    script = """
import hashlib, importlib.metadata as meta, json, sys
out = []
for d in meta.distributions():
    record = d.read_text('RECORD') or ''
    out.append((d.metadata['Name'], d.version, hashlib.sha256(record.encode()).hexdigest()))
print(json.dumps({'python':sys.version, 'packages':sorted(out)}))
"""
    envs = {'sim': repro / '.venv/bin/python', 'planner': repro / '.venv-planner/bin/python',
            'sam3': repro / '.venv-sam3/bin/python', 'pi05': Path(settings['VLA_PYTHON']),
            'qwen': Path(settings['QWEN_RUNTIME']) / 'bin/python'}
    result = {}
    for role, python in envs.items():
        env = os.environ.copy()
        if role == 'pi05':
            overlay = repro / '.vla-runtime' / ('packages-' + file_sha(repro / 'requirements-vla.txt'))
            env['PYTHONPATH'] = os.pathsep.join([str(overlay), env.get('PYTHONPATH', '')])
        raw = subprocess.check_output([str(python), '-B', '-c', script], text=True, env=env)
        result[role] = {'executable': str(python), **json.loads(raw)}
    return result
