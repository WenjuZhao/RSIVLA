import sys,signal
from pathlib import Path
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'Harness VLA/context_limit_retry/reproduction'))
import run_one
original=run_one.run_planner
def launch(command,*args,**kwargs):
    command=list(command)
    assert Path(command[2]).name=='run_qwen.py'
    command[2]=str(HERE/'planner.py')
    return original(command,*args,**kwargs)
def stop(signum,frame):
    raise SystemExit(128+signum)
if __name__=='__main__':
    for sig in (signal.SIGTERM,signal.SIGHUP):signal.signal(sig,stop)
    with patch.object(run_one,'run_planner',launch):
        raise SystemExit(run_one.main())
