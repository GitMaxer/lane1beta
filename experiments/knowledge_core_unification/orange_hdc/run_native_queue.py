"""Sequential preregistered native probes, no network/merge/default changes.
Launch only after the existing first report is fully complete. Fail-stop on any
partial/conflicting artifact; never overwrite another run. A deadline is a
start-admission limit, not a hard kill of a physical transaction.
"""
import argparse,json,sys,time,subprocess,fcntl
from pathlib import Path

def state(p):
 if not p.exists():return None
 try:return json.loads(p.read_bytes())
 except (ValueError,OSError):return None

def verified(x):return bool(x and x.get('status')=='complete'and x.get('arms')and all(a.get('root_restored')and not a.get('failure')for a in x['arms'].values()))

def main(root,assets,deadline,control):
 lock=control.with_suffix('.lock');lock.parent.mkdir(parents=True,exist_ok=True)
 with lock.open('w')as lk:
  try:fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:raise SystemExit('another native queue owns the lock')
  report=dict(status='waiting_first',deadline_epoch=deadline,jobs=[])
  def save():
   t=control.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2)+'\n');t.replace(control)
  save();first=root/'HDC06_NATIVE_8921.json'
  while time.time()<deadline:
   x=state(first)
   if verified(x):break
   if x and any(a.get('failure')for a in x.get('arms',{}).values()):report['status']='blocked_first_failure';save();return
   time.sleep(20)
  else:report['status']='deadline_before_first';save();return
  jobs=[('HDC06_NATIVE_8923.json','native_map_probe.py',8923,1800),('HDC12_NATIVE_8981.json','native_involution_probe.py',8981,2400),('HDC12_NATIVE_8983.json','native_involution_probe.py',8983,2400)]
  for filename,script,seed,minimum in jobs:
   target=root/filename;record=dict(seed=seed,report=filename,script=script);report['jobs'].append(record)
   if target.exists():
    p=state(target)
    if verified(p):record['status']='already_complete';save();continue
    record['status']='blocked_existing_partial';report['status']='blocked';save();return
   if deadline-time.time()<minimum:record['status']='deadline_before_start';report['status']='deadline';save();return
   record.update(status='running',start_epoch=time.time());report['status']='running';save();print('native queue starting',seed,flush=True)
   p=subprocess.run([sys.executable,'-u',str(root/script),'--assets',str(assets),'--out',str(target),'--seed',str(seed)],check=False)
   x=state(target);record.update(returncode=p.returncode,end_epoch=time.time(),status='complete'if p.returncode==0 and verified(x)else'failed');save()
   if record['status']!='complete':report['status']='blocked';save();return
  report['status']='complete';save()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--deadline-epoch',type=float,required=True);p.add_argument('--control',type=Path,required=True);a=p.parse_args();main(a.root.resolve(),a.assets.resolve(),a.deadline_epoch,a.control.resolve())
