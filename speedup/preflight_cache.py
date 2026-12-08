"""Reuse verified checkpoint SHA-256s on an unchanged local filesystem."""
from contextlib import ExitStack, suppress
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import stat
import time

from reproducible.identity import checkpoint_digests


def _identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _scan(protocol):
    files = {}
    for key, spec in protocol['checkpoints'].items():
        root = Path(spec['path'])
        directory = root.is_dir()
        paths = sorted(p for p in root.rglob('*') if p.is_file()) if directory else [root]
        for path in paths:
            info = path.stat()
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f'Expected a checkpoint file at {path}')
            name = path.relative_to(root).as_posix() if directory else path.name
            files[(key, name)] = (path, _identity(info))
    return files


class _Changed(RuntimeError):
    pass


def _hash_file(path, expected):
    # Pin the inode being read as well as checking the whole tree before/after.
    with path.open('rb') as f:
        if _identity(os.fstat(f.fileno())) != expected:
            raise _Changed(str(path))
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
        if _identity(os.fstat(f.fileno())) != expected:
            raise _Changed(str(path))
        return digest


def _private(fd, directory=False):
    info = os.fstat(fd)
    expected_kind = stat.S_ISDIR if directory else stat.S_ISREG
    return (expected_kind(info.st_mode) and info.st_uid == os.getuid()
            and not info.st_mode & 0o077 and (directory or info.st_nlink == 1))


def _checksum(entries):
    return hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _read_cache(root_fd):
    try:
        fd = os.open('digests.json', os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=root_fd)
        with os.fdopen(fd, 'rb') as f:
            if not _private(fd):
                raise PermissionError('Unexpected checkpoint digest cache permissions')
            record = json.load(f)
        entries = record['entries']
        if isinstance(entries, dict) and _checksum(entries) == record['checksum']:
            return entries
    except (FileNotFoundError, ValueError, TypeError, KeyError):
        pass
    return {}


def _publish(root_fd, entries):
    name = f'.sha256-{secrets.token_hex(12)}'
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=root_fd)
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump({'entries': entries, 'checksum': _checksum(entries)}, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, 'digests.json', src_dir_fd=root_fd, dst_dir_fd=root_fd)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(name, dir_fd=root_fd)


def cached_checkpoint_digests(protocol, *, cache_dir=None):
    """Return the same per-model, per-file strong digests as checkpoint_digests."""
    root = Path(cache_dir) if cache_dir is not None else Path('/tmp') / f'rsivla-weights-v1-{os.getuid()}'
    with ExitStack() as stack:
        # A cache is optional. Fall back to full content verification if unavailable.
        try:
            root.mkdir(mode=0o700, exist_ok=True)
            root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            stack.callback(os.close, root_fd)
            if not _private(root_fd, directory=True):
                return checkpoint_digests(protocol)
            lock = os.open('cache.lock', os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK,
                           0o600, dir_fd=root_fd)
            stack.callback(os.close, lock)
            if not _private(lock):
                return checkpoint_digests(protocol)
            fcntl.flock(lock, fcntl.LOCK_EX)
            cache = _read_cache(root_fd)
        except OSError:
            return checkpoint_digests(protocol)

        for attempt in range(3):
            try:
                before = _scan(protocol)
                # Linux may assign the same ctime to several same-tick writes.
                # Only populate/reuse entries after that timestamp is safely past.
                latest_ctime = max((identity[-1] for _, identity in before.values()), default=0)
                settle = (latest_ctime + 2_000_000_000 - time.time_ns()) / 1e9
                if settle > 0:
                    time.sleep(min(settle, 2.01))
                    if latest_ctime + 2_000_000_000 > time.time_ns():
                        raise _Changed('Checkpoint has an unstable change timestamp')
                result = {key: {} for key in protocol['checkpoints']}
                updates = {}
                for (key, name), (path, identity) in before.items():
                    label = str(path.absolute())
                    entry = cache.get(label)
                    if (isinstance(entry, list) and len(entry) == 2 and entry[0] == list(identity)
                            and isinstance(entry[1], str) and re.fullmatch('[0-9a-f]{64}', entry[1])):
                        digest = entry[1]
                    else:
                        digest = _hash_file(path, identity)
                        updates[label] = [list(identity), digest]
                    result[key][name] = digest
                if _scan(protocol) != before:
                    raise _Changed('Checkpoint file set or metadata changed during verification')
            except (_Changed, FileNotFoundError):
                if attempt == 2:
                    raise
                continue
            if updates:
                with suppress(OSError):
                    _publish(root_fd, {**cache, **updates})
            return result
