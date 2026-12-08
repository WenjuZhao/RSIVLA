"""Continue Object RSI on the language and object perturbations."""
from argparse import Namespace
import importlib.util
from pathlib import Path
import re
import sys
import tempfile
import os

ROOT = Path(__file__).resolve().parent
ARCHIVE = Path('/disk1/wjzh/LLMDM/runs/harness-vla')
OLD = ARCHIVE / 'rsi_object_40pairs_20261123_run01'
BASE = ARCHIVE / 'formal_object_40pairs_context_limit_20261123_115829_x_789h0o'
FIRST, SECOND, THIRD = [ARCHIVE / f'object_extension_20pairs_seed{s}_202611{day}_run01'
                        for s, day in [(5,24),(6,24),(7,25)]]
SUITES = ('libero_object_lan', 'libero_object_object')
SEEDS = list(range(3,8))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def history(r, driver, prior6, prior7):
    _, bank, sources = driver.verify_prior(r, OLD, BASE)
    _, bank, sources = prior6.verify_seed5(driver,r,FIRST,OLD,BASE,bank,sources)
    _, bank, sources = prior7.verify_seed6(driver,r,SECOND,FIRST,OLD,BASE,bank,sources)
    plan = r.read_json(THIRD / 'extension_plan.json')
    if plan['initial_experience'] != sources or r.read_json(THIRD/'extension_state.json')['status'] != 'complete':
        raise ValueError('Incomplete or inconsistent seed-7 history')
    waves = [tuple(r.Scene(s,t,7) for s in driver.SUITES) for t in range(10)]
    baseline = driver.load_seed5_baseline(r, THIRD/'baseline',waves)
    for n, wave in enumerate(waves,1):
        for arm in driver.SCHEMES:
            memory = r.build_memory(bank[arm],arm)
            if (THIRD/'memories'/f'wave-{n:02}-{arm}.txt').read_text() != memory:
                raise ValueError('Historical memory changed')
            for scene in wave:
                score,review = r.load_case(THIRD,scene,arm,baseline)
                if not score or not review:
                    raise ValueError(f'Missing verified history for {scene} {arm}')
                attempt=Path(score['attempt'])
                if (attempt/'rsi_memory.txt').read_text() != memory:
                    raise ValueError(f'Unexpected memory in {attempt}')
                bank[arm].append(review)
                sources.append(dict(**vars(scene),scheme=arm,attempt=str(attempt),
                                    reflection_sha256=r.sha256(attempt/'episode/reflection.json')))
    return bank,sources


def main():
    prior7=load('previous7',THIRD/'implementation/continue_eval.py')
    prior6=prior7.load_previous(SECOND)
    driver=prior6.load_driver(FIRST)
    r,b,ext=driver.import_schedulers(OLD)
    lock=b.try_lock(ROOT/'extension.lock')
    if lock is None:
        raise RuntimeError('Batch already running')
    def state(status,phase,**extra):
        r.write_json(ROOT/'extension_state.json',dict(status=status,phase=phase,updated_utc=r.utc_now(),pid=os.getpid(),**extra))
    with lock:
        phase='verify_prior'
        try:
            state('running',phase)
            notices=r.policy_notices()
            banks,sources=history(r,driver,prior6,prior7)
            waves=[tuple(r.Scene(s,t,seed) for s in SUITES) for seed in SEEDS for t in range(10)]
            worker=ROOT/'worker'
            hashes={p.name:r.sha256(p) for p in worker.glob('*.py')}
            manifest=dict(suites=SUITES,seeds=SEEDS,waves=[[vars(s) for s in w] for w in waves],
                          initial_case_count={k:len(v) for k,v in banks.items()},initial_experience=sources,
                          worker_sha256=hashes,coordinator_sha256=r.sha256(Path(__file__)),
                          baseline_protocol=r.protocol_identity())
            manifest['suites']=list(SUITES)
            plan=ROOT/'extension_plan.json'
            if plan.exists() and r.read_json(plan)!=manifest:
                raise ValueError('Extension manifest changed')
            r.write_json(plan,manifest)
            driver.SUITES=SUITES
            old_conflict=driver.resource_conflict
            driver.resource_conflict=lambda p,o: old_conflict(p,o) or prior7.kv_startup_shortage(driver,p,o)
            original_failure=driver.current_failure
            def current_failure(module,phase,root,started):
                if phase=='baseline':
                    return original_failure(module,phase,root,started)
                reason=module.read_json(root/'progress.json')['status']
                match=re.search(r"尝试上限 .*suite='(libero_object_(?:lan|object))', task=(\d+), seed=(\d+)\), '(task|action)'",reason)
                if match:
                    suite,task,seed,arm=match.groups()
                    folder=module.Scene(suite,int(task),int(seed)).directory(root,arm)
                    files=[p for p in folder.glob('attempt-*/rsi_worker.json') if p.stat().st_mtime_ns>=started]
                    if files:
                        return max(files,key=lambda p:p.stat().st_mtime_ns).parent
                return None
            driver.current_failure=current_failure
            gpus=[4,5,6,7,0,1,2,3]
            args=Namespace(max_resource_retries=4)
            baseline_dir=ROOT/'baseline'
            ba=Namespace(output_dir=baseline_dir,gpus=gpus,tasks=list(range(10)),suites=list(SUITES),seeds=SEEDS,
                         seed_waves=True,episode_steps=10000,auto_balance=True,pi05_gpu=None,first_harness_alone=False,max_parallel=4)
            offsets={}
            phase='baseline'
            driver.run_phase(r,args,phase,baseline_dir,lambda:b.run(ba),state,notices,offsets)
            phase='rsi'
            # Only the episode CLI suite whitelist differs from the old worker.
            r.HERE=ext.HERE=worker
            driver.bind_extension(r,ext,waves,banks,hashes,offsets)
            def report(root,baseline,records,active,wave,message):
                with tempfile.TemporaryDirectory(dir=root) as tmp:
                    staging=Path(tmp)
                    driver.make_report(r,waves,staging,baseline,records,active,wave,message)
                    j=r.read_json(staging/'progress.json')
                    for i,row in enumerate(j['pairs']):
                        row['prior_case_count']=100+2*(i//2)
                    r.write_json(staging/'progress.json',j)
                    p=staging/'progress.md'
                    p.write_text(p.read_text().replace('种子 5 扩展评测','Object-Lan 与 Object-Object 扩展评测').replace('先前 40 个回合','先前 100 个回合'))
                    for name in ['progress.md','action_diagnosis.md','progress.json']:
                        (staging/name).replace(root/name)
            ext.report=report
            ra=Namespace(output_dir=ROOT,baseline_root=baseline_dir,gpus=gpus,max_attempts=2)
            driver.run_phase(r,args,phase,ROOT,lambda:ext.run(ra),state,notices,offsets)
            final=r.read_json(ROOT/'progress.json')
            if final['matched']!=100 or final['valid_reflections']!={'task':100,'action':100}:
                raise ValueError('Missing paired results')
            state('complete','complete',matched=100)
        except BaseException as exc:
            state('paused',phase,detail=str(exc))
            raise


if __name__=='__main__':
    main()
