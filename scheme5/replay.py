"""Replay the silent gate against paired arm-four logs through the first terminal event."""
import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re

ROOT = Path('/home/wjzh/project/RSIVLA')
ARCHIVE = Path('/disk1/wjzh/LLMDM/runs/harness-vla')
BATCHES = (
    ARCHIVE / 'rsi_object_40pairs_20261123_run01',
    *sorted(ARCHIVE.glob('object_extension_20pairs_seed[567]*')),
    ROOT / 'object_lan_object_seeds3-7',
)
RETURN = re.compile(r'^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d \w+ \[api_loop\] \[tool<\] (\w+): (.*)')
STEP = re.compile(r'^\s*\{\s*"step"\s*:\s*(\d+)\s*[,}]')

def read(path):
    return json.loads(path.read_bytes())

def replay(gate_class, row):
    action = Path(row['arms']['action']['attempt'])
    task = Path(row['arms']['task']['attempt'])
    bank = (task / 'rsi_memory.txt').read_bytes()
    assert sha256(bank).hexdigest() == read(task/'rsi_worker.json')['memory_sha256']
    gate = gate_class([json.loads(line) for line in bank.splitlines()])
    ep = action / 'episode'
    steps = {z['step_idx']:z for z in read(ep/'states.json')['steps'] if z.get('command')}
    seen = set()
    end = min((idx for idx,step in steps.items() if step.get('terminated') or step.get('truncated')), default=max(steps,default=0))
    events = []
    lines=(ep/'run.log').read_text(errors='replace').splitlines()
    for line_no, line in enumerate(lines, 1):
        header = RETURN.match(line[:2000])
        if not header:
            continue
        name, payload = header.groups()
        match = STEP.match(payload)
        if not match:
            continue
        idx = int(match[1])
        if idx > end:
            break
        z=steps.get(idx)
        if idx in seen or not z or name != z['command']['action']:
            continue
        seen.add(idx)
        cmd={k:v for k,v in z['command'].items() if k!='action'}
        # Toolkit logs the untruncated primitive payload as command/result in states.json.
        returned={'step':idx, 'state':z['state'], 'terminated':z['terminated'], 'truncated':z['truncated'],
                  'log':{'command':z['command'],'result':z['result'],'elapsed_s':z['elapsed_s']}}
        alarm = gate.observe(name,cmd,returned)
        if alarm:
            later=[(i,l) for i,l in enumerate(lines[line_no:],line_no+1) if l[:4].isdigit() and ' [api_loop] [tool>] ' in l]
            post_time=[l[:19] for l in lines[line_no:] if re.match(r'^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d ',l)]
            remaining=(datetime.fromisoformat(post_time[-1])-datetime.fromisoformat(line[:19])).total_seconds() if post_time else 0
            events.append(dict(step=idx,line=line_no, subsequent_tool_calls=len(later),
                               seconds_until_last_logged_activity=remaining,**alarm))
        if z['terminated'] or z['truncated']:
            break
    return dict(suite=row['suite'],task=row['task'],seed=row['seed'],
                group='/'.join(row['arms'][arm]['verdict'] for arm in ('task','action')),
                preterminal_actions=end, returned_actions=len(seen),
                missing_tool_returns=sorted(set(range(1,end+1))-seen),
                alarms=events)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--planner',type=Path,default=Path(__file__).with_name('planner.py'))
    p.add_argument('--output',type=Path,default=Path(__file__).with_name('replay.json'))
    args=p.parse_args()
    spec=importlib.util.spec_from_file_location('replayed_planner',args.planner)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows=[replay(mod.EvidenceGate,row) for d in BATCHES for row in read(d/'progress.json')['pairs']]
    assert len({(r['suite'],r['task'],r['seed']) for r in rows})==200
    groups={}
    for r in rows:
        g=groups.setdefault(r['group'],dict(cases=0,triggered_cases=0,total_alarms=0,reasons=Counter()))
        g['cases']+=1
        g['triggered_cases']+=bool(r['alarms'])
        g['total_alarms']+=len(r['alarms'])
        g['reasons'].update(e['reason'] for e in r['alarms'])
    assert {k:g['cases'] for k,g in groups.items()}=={'success/success':118,'success/failure':34,'failure/success':40,'failure/failure':8}
    report=dict(planner_sha256=sha256(args.planner.read_bytes()).hexdigest(),source='arm four native primitive results matched to returned tools in run.log; cutoff at native termination',groups=groups,rows=rows)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(groups))
    print('native steps without tool return',sum(len(row['missing_tool_returns']) for row in rows))

if __name__=='__main__':
    main()
