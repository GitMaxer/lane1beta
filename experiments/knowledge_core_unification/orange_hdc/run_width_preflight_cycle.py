"""Single bounded prospective read-only experiment and independent verify."""
from pathlib import Path
import argparse,fcntl,json,sys,time
from native_deadline_child import run_until_deadline
def main(root,assets,control,deadline):
    with control.with_suffix('.lock').open('w')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=root/'HDC240_NATIVE_24017.json'
        if result.exists():raise RuntimeError('existing evidence; do not overwrite')
        record=dict(status='running',deadline_epoch=deadline,start_epoch=time.time(),report=result.name)
        def save():
            p=control.with_suffix('.tmp');p.write_text(json.dumps(record,indent=2)+'\n');p.replace(control)
        save()
        rc,stop=run_until_deadline([sys.executable,'-u',str(root/'native_width_preflight.py'),'--assets',str(assets),'--out',str(result)],deadline)
        record.update(returncode=rc,status='cutoff_partial'if stop else'failed'if rc else'verifying',native_end_epoch=time.time());save()
        if rc==0 and not stop:
            rc2,stop2=run_until_deadline([sys.executable,str(root/'verify_native_width_preflight.py'),str(result),str(root/'HDC240_NATIVE_24017_VERIFIED.json'),'--assets',str(assets)],deadline)
            record.update(verifier_returncode=rc2,status='complete'if rc2==0 and not stop2 else'complete_pending_verifier'if stop2 else'verifier_failed')
        record['end_epoch']=time.time();save()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--control',type=Path,required=True);p.add_argument('--deadline',type=float,required=True);a=p.parse_args();main(a.root,a.assets,a.control,a.deadline)
