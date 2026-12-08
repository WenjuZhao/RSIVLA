"""Paired evaluation of one action-first, conditionally guided rollout per historical scene."""
import csv
import hashlib
import json
import os
import re
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
REPRO=HERE.parent/'Harness VLA/context_limit_retry/reproduction'
sys.path.insert(0,str(REPRO))
import run_paired as base

ARCHIVE=Path('/disk1/wjzh/LLMDM/runs/harness-vla')
BATCHES=[ARCHIVE/'rsi_object_40pairs_20261123_run01',
         *sorted(ARCHIVE.glob('object_extension_20pairs_seed[567]*')),
         HERE.parent/'object_lan_object_seeds3-7']
ARMS=('pi05','qwen','task','action')
RAW=Path('/tmp')/f'rsivla-action-first-200-{os.getuid()}'
STATE=HERE/'results'

def read(p):
    return json.loads(p.read_bytes())

def digest(data):
    return hashlib.sha256(data).hexdigest()

def put(path,value):
    data=json.dumps(value,ensure_ascii=False,indent=2).encode()
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(data)
    Path(f.name).replace(path)

def prepare():
    (STATE/'banks').mkdir(parents=True,exist_ok=True)
    cases={}
    for folder in BATCHES:
        rows=read(folder/'progress.json')['pairs']
        for row in rows:
            suite,t,seed=(row[k] for k in ('suite','task','seed'))
            key=f'{suite}_{t}_{seed}'
            arms=row['arms']
            assert row['status']=='matched' and key not in cases
            rgb=arms['pi05']['initial_rgb_sha256']
            goal=arms['pi05']['task_language']
            assert all(arms[m]['initial_rgb_sha256']==rgb and arms[m]['task_language']==goal for m in ARMS)
            banks={}
            for arm in ('task','action'):
                attempt=Path(arms[arm]['attempt'])
                source=(attempt/'rsi_memory.txt').read_bytes()
                meta=read(attempt/'rsi_worker.json')
                assert digest(source)==meta['memory_sha256']
                banks[arm]=[json.loads(l) for l in source.splitlines()]
                assert len(banks[arm])==meta['prior_case_count']
                recovered='\n'.join(json.dumps(lesson,ensure_ascii=False,separators=(',',':')) for lesson in banks[arm]).encode()
                if recovered!=source:
                    raise ValueError(f'Historical snapshot cannot be reproduced exactly: {attempt}')
            blob=json.dumps(banks,ensure_ascii=False).encode()
            bank=STATE/'banks'/f'{digest(blob)}.json'
            if not bank.exists():bank.write_bytes(blob)
            assert bank.read_bytes()==blob
            cases[key]=dict(suite=suite,task=t,seed=seed,goal=goal,rgb=rgb,bank=bank.name,
                            reference={m:arms[m]['verdict'] for m in ARMS})
    assert len(cases)==200
    manifest=dict(method='action_first_task_recovery',cases=cases,code={n:base.sha256(HERE/n) for n in ('planner.py','episode.py','evaluate.py')},
                  protocol=base.protocol_identity())
    assert manifest['protocol']==read(BATCHES[0]/'plan.json')['baseline_protocol']
    plan=STATE/'plan.json'
    if plan.exists() and read(plan)!=manifest:raise RuntimeError('Run manifest changed')
    put(plan,manifest)
    return cases

def publish(cases,results,active,status):
    groups={}
    for case in cases.values():
        label='/'.join(case['reference'][m] for m in ('task','action'))
        group=groups.setdefault(label,dict(planned=0,completed=0,success=0,intervened=0,success_after_intervention=0))
        group['planned']+=1
    for key,score in results.items():
        a=cases[key]['reference']
        label='/'.join(a[m] for m in ('task','action'))
        g=groups[label]
        if score['gate_events']:
            g['intervened']+=1
            g['success_after_intervention']+=score['verdict']=='success'
        g['completed']+=1
        g['success']+=score['verdict']=='success'
    put(STATE/'progress.json',dict(updated=base.utc_now(),status=status,planned=len(cases),
        completed=len(results),successes=sum(s['verdict']=='success' for s in results.values()),
        method='action_first_task_recovery',by_historical_task_action=groups,active={gpu:j[0] for gpu,j in active.items()}))
    with tempfile.NamedTemporaryFile('w',dir=STATE,newline='',encoding='utf-8-sig',delete=False) as f:
        w=csv.writer(f);w.writerow(['suite','task','seed',*ARMS,'fusion','rollout_seconds','Qwen_requests','interventions'])
        for key,c in cases.items():
            s=results.get(key,{})
            w.writerow([c['suite'],c['task'],c['seed'],*[c['reference'][m] for m in ARMS],s.get('verdict','pending'),s.get('wall_s'),s.get('requests'),s.get('gate_events')])
    Path(f.name).replace(STATE/'paired.csv')

def score_attempt(p,c):
    score=base.scored_result(p)
    if score is None:return None
    if score['initial_rgb_sha256']!=c['rgb'] or score['task_language']!=c['goal'] or score['initial_rgb_size']!=[256,256]:
        raise RuntimeError(f'Initial state mismatch: {p}')
    conf=read(p/'episode/configuration.json')
    if any(conf[k]!=c[k] for k in ('suite','task','seed')):raise RuntimeError(f'Scene mismatch: {p}')
    log=(p/'episode/run.log').read_text(errors='replace')
    req=re.findall(r'\[usage\].*?requests=(\d+)',log)
    score['requests']=int(req[-1]) if req else None
    audit=p/'gate_events.jsonl'
    if not audit.is_file():
        raise RuntimeError(f'Gate initialization missing: {p}')
    journal=[json.loads(line) for line in audit.read_text().splitlines() if line]
    source=read(STATE/'banks'/c['bank'])
    expected=digest('\n'.join(json.dumps(entry,ensure_ascii=False,separators=(',',':')) for entry in source['action']).encode())
    if not journal or journal[0].get('event')!='init' or journal[0].get('action_sha256')!=expected:
        raise RuntimeError(f'Action memory verification failed: {p}')
    score['gate_events']=len([event for event in journal if event.get('event')=='intervention'])
    return score

def main():
    STATE.mkdir(exist_ok=True)
    controller=base.try_lock(STATE/'controller.lock')
    if controller is None:raise RuntimeError('Already running')
    RAW.mkdir(mode=0o700,exist_ok=True)
    if RAW.stat().st_uid!=os.getuid():raise RuntimeError('Wrong owner of raw directory')
    cases=prepare()
    locks=Path('/tmp')/f'rpent-gpu-locks-{os.getuid()}'
    locks.mkdir(mode=0o700,exist_ok=True)
    scores=STATE/'scores.json'
    results=read(scores) if scores.exists() else {}
    waiting=[];active={};tries={};notices=base.policy_notices()
    status='running'
    try:
        for key,c in cases.items():
            if key in results:continue
            for p in sorted((RAW/key).glob('attempt-*')):
                s=score_attempt(p,c)
                if s:
                    results[key]=s
                    break
            if key not in results:waiting.append(key)
        put(scores,results)
        while waiting or active:
            if base.policy_notices()!=notices and status=='running':
                status='paused: GPU policy notice changed'
            for gpu,(key,proc,lock,p,start) in list(active.items()):
                if proc.poll() is None:continue
                put(p/'worker.json',dict(returncode=proc.returncode,wall_s=time.monotonic()-start))
                try:s=score_attempt(p,cases[key])
                finally:lock.close()
                del active[gpu]
                if s is not None:
                    results[key]=s
                    put(scores,results)
                    print(base.utc_now(),key,s['verdict'],len(results),flush=True)
                elif tries[key]<3:
                    waiting.append(key)
                else:
                    status=f'paused: repeated inconclusive attempts for {key}'
            if status!='running' and not active:break
            for gpu in (4,5,6,7,0,1,2,3):
                if status!='running' or not waiting or len(active)>=4:break
                if gpu in active:continue
                lock=base.try_lock(locks/f'gpu-{gpu}.lock')
                if lock is None:continue
                if not base.gpu_available(gpu,'qwen'):
                    lock.close();continue
                key=waiting.pop(0);c=cases[key]
                folder=RAW/key
                folder.mkdir(exist_ok=True)
                number=max([int(p.name.split('-')[1]) for p in folder.glob('attempt-*')]+[0])+1
                p=folder/f'attempt-{number:04}';p.mkdir()
                tries[key]=tries.get(key,0)+1
                cmd=[sys.executable,'-u','-B',str(HERE/'episode.py'),'--planner','qwen','--suite',c['suite'],'--task',str(c['task']),'--seed',str(c['seed']),'--single-gpu',str(gpu),'--max-episode-steps','10000','--planner-timeout-s','1200','--output-dir',str(p/'episode')]
                with (p/'launcher.log').open('w') as f:
                    proc=subprocess.Popen(cmd,env=dict(os.environ,FUSION_BANK=str(STATE/'banks'/c['bank']),FUSION_AUDIT_LOG=str(p/'gate_events.jsonl'),QWEN_MAX_MODEL_LEN='65536',QWEN_GPU_MEMORY_UTILIZATION='0.76'),stdout=f,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock.fileno(),controller.fileno()))
                active[gpu]=(key,proc,lock,p,time.monotonic())
                print(base.utc_now(),'started',key,gpu,flush=True)
            publish(cases,results,active,status)
            if active or waiting:time.sleep(6)
        status='complete' if len(results)==200 else status
    except BaseException as exc:
        status=f'paused: {type(exc).__name__}: {exc}'
        raise
    finally:
        for _,proc,lock,_,_ in active.values():
            if proc.poll() is None:os.killpg(proc.pid,signal.SIGTERM)
            proc.wait();lock.close()
        active.clear()
        publish(cases,results,active,status)
if __name__=='__main__':main()
