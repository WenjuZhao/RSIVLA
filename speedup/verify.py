"""Compare independent reference and accelerated rollouts, including inference inputs and outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'reproducible'))
import compare as strict


def adapter_manifest(policy):
    files = ['run_fast.py', 'verify.py', 'preflight_cache.py']
    if policy:
        files.extend(['vla-python.sh', 'run_vla_ondemand.py'])
        if (HERE / 'policy.py').is_file():
            files.append('policy.py')
    return {'loader': 'cpu_snapshot' if policy else 'original',
            'preflight': 'local_sha256_cache_v1',
            'sha256': {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in files}}


def archive_runs(group):
    status = strict.read_json(group / 'status.json')
    strict.require(status['status'] == 'complete' and status['completed'] == status['planned'] and
                   status['completed'] > 0, f'Incomplete group: {group}')
    return [group / f'run-{i}' for i in range(1, status['completed'] + 1)]


def elapsed(run):
    return ((run / 'episode/summary.json').stat().st_mtime_ns - (run / 'run.json').stat().st_mtime_ns) / 1e9


def compare_original(original, accelerated):
    strict.require(original.resolve() != accelerated.resolve(), 'Two independent archives are required')
    reference, variant = archive_runs(original), archive_runs(accelerated)
    ref = reference[0]
    original_protocol = strict.read_json(ref / 'protocol.json')
    strict.require('performance_adapter' not in original_protocol['runtimes'], 'Reference must use the original launcher')
    manifest = strict.read_json(variant[0] / 'protocol.json')['runtimes']['performance_adapter']
    strict.require(manifest == adapter_manifest(manifest['loader'] == 'cpu_snapshot'), 'Adapter fingerprint differs')
    comparisons = []
    for group, trials in ((original, reference), (accelerated, variant)):
        baseline_protocol = strict.read_json(group / 'protocol.json')
        for run in trials:
            strict.require(strict.read_json(run / 'protocol.json') == baseline_protocol,
                           f'Protocol differs within {group}')
            if run == ref:
                continue
            protocol = dict(baseline_protocol)
            if group == accelerated:
                protocol['runtimes'] = dict(protocol['runtimes'])
                strict.require(protocol['runtimes'].pop('performance_adapter') == manifest, 'Mixed performance adapters')
            strict.require(protocol == original_protocol, 'Experiment inputs, code, settings or device differ')
            outcome = strict.compare(ref, run)
            # The only allowed difference is the fully checked performance_adapter above.
            if group == accelerated:
                outcome['first_difference_by_layer'].pop('protocol', None)
            outcome['status'] = 'different' if outcome['first_difference_by_layer'] else 'match'
            comparisons.append(outcome)
    times = [[round(elapsed(r), 3) for r in trials] for trials in (reference, variant)]
    before, after = map(statistics.mean, times)
    return {'status': 'match' if all(c['status'] == 'match' for c in comparisons) else 'different',
            'adapter': manifest, 'original_seconds': times[0], 'accelerated_seconds': times[1],
            'mean_seconds_saved': round(before - after, 3),
            'percent_less_wall_time': round(100 * (1 - after / before), 2),
            'timing_scope': 'run.json to finalized episode summary; excludes launcher preflight',
            'comparisons': comparisons}


def write_report(path, report):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)
    print(f"{report['status']}: {path}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original', type=Path)
    parser.add_argument('accelerated', type=Path)
    args = parser.parse_args()
    result = compare_original(args.original.resolve(), args.accelerated.resolve())
    write_report(args.accelerated / 'against-original.json', result)
    raise SystemExit(result['status'] != 'match')
