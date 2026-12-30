"""Sequential follow-on identity factor probes after completed native queue.
One owner at a time; refuse existing partial artifacts/failed predecessor.
"""
import argparse,json,sys,time,subprocess,fcntl
from pathlib import Path
from run_native_queue import state

def verified(x):return bool(x and x.get('status')=='complete'and x.get('root_restored')and set(x.get('B_arms',{}))=={'context_only','identity_context'}and all(a.get('fork_restored')==x.get('fork_root') for a in x['B_arms'].values()))

def main(root,assets,deadline,control,predecessor):
 lock=control.with_suffix('.lock');lock.parent.mkdir(parents=True,exist_ok=True)
 with lock.open('w')as lk:
  try:fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:raise SystemExit('another identity native queue owns the lock')
  report=dict(status='waiting_predecessor',deadline_epoch=deadline,jobs=[])
  def save():p=control.with_suffix('.tmp');p.write_text(json.dumps(report,indent=2)+'\n');p.replace(control)
  save()
  while time.time()<deadline:
   x=state(predecessor)
   if x and x.get('status')=='complete':break
   if x and x.get('status','').startswith(('blocked','deadline','failed')):report['status']='blocked_predecessor';save();return
   time.sleep(20)
  else:report['status']='deadline_before_predecessor';save();return
  for seed in(8921,9081,9083):
   filename=f'HDC22_NATIVE_{seed}.json';target=root/filename;record=dict(seed=seed,report=filename);report['jobs'].append(record)
   if target.exists():
    if verified(state(target)):record['status']='already_complete';save();continue
    record['status']='blocked_existing_partial';report['status']='blocked';save();return
   if deadline-time.time()<1800:record['status']='deadline_before_start';report['status']='deadline';save();return
   record.update(status='running',start_epoch=time.time());report['status']='running';save();args=[sys.executable,'-u',str(root/'native_identity_fork.py'),'--assets',str(assets),'--out',str(target),'--seed',str(seed)]
   if seed==8921:args+=['--reference',str(root/'HDC06_NATIVE_8921.json')]
   p=subprocess.run(args,check=False);record.update(returncode=p.returncode,end_epoch=time.time(),status='complete'if p.returncode==0 and verified(state(target))else'failed');save()
   if record['status']!='complete':report['status']='blocked';save();return
  report['status']='complete';save()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--deadline-epoch',type=float,required=True);p.add_argument('--control',type=Path,required=True);p.add_argument('--predecessor',type=Path,required=True);a=p.parse_args();main(a.root.resolve(),a.assets.resolve(),a.deadline_epoch,a.control.resolve(),a.predecessor.resolve())
