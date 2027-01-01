"""One bounded prospective native factorial job, with terminal independent verifier."""
from pathlib import Path
import argparse,fcntl,json,sys,time,subprocess
from native_deadline_child import run_until_deadline
def main(root,assets,control,deadline):
    with control.with_suffix('.lock').open('w')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=root/'HDC223_NATIVE_22217.json'
        if result.exists():raise RuntimeError('refuse duplicate existing native arm')
        record=dict(status='running',deadline_epoch=deadline,start_epoch=time.time(),report=result.name)
        def save():
            p=control.with_suffix('.tmp');p.write_text(json.dumps(record,indent=2)+'\n');p.replace(control)
        save()
        rc,cutoff=run_until_deadline([sys.executable,'-u',str(root/'native_onset_factorial_fork.py'),'--assets',str(assets),'--out',str(result)],deadline)
        record.update(returncode=rc,status='cutoff_partial'if cutoff else'failed'if rc!=0 else'verifying',native_end_epoch=time.time());save()
        if rc==0 and not cutoff:
            q=json.loads(result.read_bytes())
            if q.get('status')!='complete'or not q.get('root_restored'):record['status']='failed_terminal_contract';save();return
            # Bounded verifier only if sufficient remaining time; no new native experiment.
            if deadline-time.time()<120:record['status']='complete_pending_verifier';save();return
            out=root/'HDC223_NATIVE_22217_VERIFIED.json'
            rc2,stop=run_until_deadline([sys.executable,str(root/'verify_native_onset_factorial_fork.py'),str(result),str(out),'--assets',str(assets)],deadline)
            record.update(verifier_returncode=rc2,status='complete'if rc2==0 and not stop else'complete_pending_verifier'if stop else'verifier_failed');save()
        record['end_epoch']=time.time();save()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--control',type=Path,required=True);p.add_argument('--deadline',type=float,required=True);a=p.parse_args();main(a.root,a.assets,a.control,a.deadline)
