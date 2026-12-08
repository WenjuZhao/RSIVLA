"""Compare eager and graph-enabled speedup archives and report their observed timing."""
import argparse
from datetime import datetime
import hashlib
from pathlib import Path
import re
import sys

from run_graph import ROOT, graph_manifest
from verify import adapter_manifest, archive_runs, elapsed, write_report
import compare as strict


def model_intervals(episode):
    after_tool = None
    waits = {}
    turn_wait = None
    write_waits = []
    for line in (episode / 'run.log').read_text().splitlines():
        if '[api_loop] [tool<]' in line:
            after_tool = datetime.fromisoformat(line[:19])
        elif '[api_loop] === turn ' in line and after_tool is not None:
            turn_wait = (datetime.fromisoformat(line[:19]) - after_tool).total_seconds()
            turn = int(line.split('=== turn ')[1].split('/')[0])
            waits[turn] = turn_wait
            after_tool = None
        elif '[api_loop] [tool>] write_text_file(' in line and turn_wait is not None:
            write_waits.append(turn_wait)
            turn_wait = None  # Multiple writes in one reply share its request time.
    return waits, write_waits


def timing(run):
    episode = run / 'episode'
    transcript = strict.read_json(next(episode.glob('transcript_*.json')))
    waits, write_waits = model_intervals(episode)
    return {'episode_wall_s': round(elapsed(run), 3), 'agent_wall_s': transcript['elapsed_s'],
            'seconds_tool_result_to_next_model_response': sum(waits.values()), 'intervals_counted': len(waits),
            'output_tokens': transcript['stats']['total_output_tokens'],
            'seconds_for_responses_with_write_text_file': write_waits}


def common_prefix_timing(reference, candidate):
    journals = [strict.read_rows(run / 'episode/qwen_requests.jsonl') for run in (reference, candidate)]
    waits = [model_intervals(run / 'episode')[0] for run in (reference, candidate)]
    turns = []
    matched = 0
    for left, right in zip(*journals):
        if left != right:
            break
        matched += 1
        if left['role'] == 'planner' and all(left['index'] in intervals for intervals in waits):
            turns.append(left['index'])
    return {'identical_initial_requests_and_responses': matched, 'timed_planner_turns': turns,
            'eager_seconds': sum(waits[0][n] for n in turns), 'candidate_seconds': sum(waits[1][n] for n in turns)}


def validate_backend(run, graph):
    log = (run / 'episode/qwen_server.log').read_text()
    config = next((line for line in log.splitlines() if 'Initializing a V1 LLM engine' in line), '')
    strict.require('CompilationMode.NONE' in config, 'Torch compilation must be disabled in both runs')
    strict.require(('enforce_eager=False' if graph else 'enforce_eager=True') in config,
                   f'Unexpected eager setting in {run}')
    if graph:
        strict.require('CUDAGraphMode.FULL_DECODE_ONLY' in config and "'cudagraph_capture_sizes': [1]" in config,
                       f'Unexpected graph mode or capture size in {run}')
        match = re.search(r'Graph capturing finished in ([\d.]+) secs, took ([\d.]+) GiB', log)
        strict.require(match is not None, f'Missing completed graph capture in {run}')
        return {'capture_seconds': float(match[1]), 'capture_memory_GiB': float(match[2])}
    strict.require('CUDAGraphMode.NONE' in config, f'Unexpected CUDA graph in {run}')
    return {}


def compare_groups(eager, graph):
    strict.require(eager.resolve() != graph.resolve(), 'Use independent archives')
    reference, candidate = archive_runs(eager), archive_runs(graph)
    protocol = strict.read_json(eager / 'protocol.json')
    strict.require('qwen_decode' not in protocol['runtimes'], 'Expected eager reference')
    perf = protocol['runtimes']['performance_adapter']
    strict.require(adapter_manifest(perf['loader'] == 'cpu_snapshot') == perf, 'Unexpected speedup adapter')
    expected = {**protocol, 'runtimes': {**protocol['runtimes'], 'qwen_decode': graph_manifest()}}
    strict.require(strict.read_json(graph / 'protocol.json') == expected, 'Graph, scene, device or protocol differs')
    timings = {'eager': [], 'graph': []}
    comparisons = []
    for name, runs, group_protocol in [('eager', reference, protocol), ('graph', candidate, expected)]:
        for run in runs:
            strict.require(strict.read_json(run / 'protocol.json') == group_protocol, f'Unexpected protocol in {run}')
            backend = validate_backend(run, name == 'graph')
            timings[name].append({**timing(run), **backend})
            if run != reference[0]:
                result = strict.compare(reference[0], run)
                if name == 'graph':
                    # Both group and run protocols were matched above, including the adapter hash.
                    result['first_difference_by_layer'].pop('protocol', None)
                    result['identical_prefix_timing'] = common_prefix_timing(reference[0], run)
                result['status'] = 'different' if result['first_difference_by_layer'] else 'match'
                comparisons.append(result)
    return {
        'status': 'match' if all(item['status'] == 'match' for item in comparisons) else 'different',
        'comparisons': comparisons, 'timing': timings,
        'timing_scope': 'Episode wall includes service startup and finalization. Tool-result to next model-response intervals include client, prefill and decoding, exclude first turn and tool execution, and use second-resolution run.log timestamps.',
        'verifier_sha256': {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                            for path in (Path(__file__).resolve(), ROOT / 'reproducible/compare.py')},
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('eager', type=Path)
    parser.add_argument('graph', type=Path)
    args = parser.parse_args()
    try:
        report = compare_groups(args.eager.resolve(), args.graph.resolve())
    except (ValueError, OSError, KeyError, StopIteration, TypeError) as exc:
        report = {'status': 'unverified', 'reason': str(exc)}
    write_report(args.graph / 'against-eager.json', report)
    raise SystemExit({'match': 0, 'different': 1, 'unverified': 2}[report['status']])
