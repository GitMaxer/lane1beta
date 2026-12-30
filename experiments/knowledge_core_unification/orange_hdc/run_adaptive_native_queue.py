"""Contingent native continuation after completed identity common-A forks.
Prioritize retention guard only if independent identity-only runs fail full
A/B gate; then mixed-length STOP and explicit source-availability abstention.
Start-admission is cutoff-bounded, no source changes or external commits.
"""
import argparse,json,sys,time,subprocess,fcntl
from pathlib import Path
from run_native_queue import state,verified as verify_simple

def verify_fork(x,names,key='B_arms'):
 return bool(x and x.get('status')=='complete'and x.get('root_restored')and set(x.get(key,{}))==set(names)and all(a.get('fork_restored')==x.get('fork_root')for a in x[key].values()))

def main(root,assets,deadline,control,predecessor):
 lock=control.with_suffix('.lock');lock.parent.mkdir(parents=True,exist_ok=True)
 with lock.open('w')as lk:
  try:fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:raise SystemExit('another adaptive queue owns lock')
  report=dict(status='waiting_identity',deadline_epoch=deadline,jobs=[])
  def save():p=control.with_suffix('.tmp');p.write_text(json.dumps(report,indent=2)+'\n');p.replace(control)
  save()
  while time.time()<deadline:
   x=state(predecessor)
   if x and x.get('status')=='complete':break
   if x and x.get('status','').startswith(('blocked','deadline','failed')):report['status']='blocked_predecessor';save();return
   time.sleep(20)
  else:report['status']='deadline_before_predecessor';save();return
  results={seed:state(root/f'HDC22_NATIVE_{seed}.json')for seed in(8921,9081,9083)}
  if not all(verify_fork(r,('context_only','identity_context'))for r in results.values()):report['status']='blocked_identity_receipt';save();return
  independent=[results[s]['B_arms']['identity_context']['outcome']for s in(9081,9083)]
  full=all(r['A_previous']==r['A_retained']==r['A_all']==r['B_all']==6 for r in independent);report['identity_full_independent']=full;report['identity_outcomes']=independent
  jobs=[]
  if not full:
   for seed in(8921,9081):jobs.append((f'HDC24_NATIVE_{seed}.json','native_identity_guard_fork.py',seed,2400,'guard'))
   for seed in(8921,9081):jobs.append((f'HDC30_NATIVE_{seed}.json','native_peer_phase_fork.py',seed,2400,'peer_phase'))
  else:report['guard_skipped']='independent identity-only gate full';save()
  jobs.extend((f'HDC27_NATIVE_{s}.json','native_dht_live_probe.py',s,1200,'physical_dht')for s in(9121,9123))
  jobs.extend((f'HDC25_NATIVE_{s}.json','native_phase_probe.py',s,1800,'phase')for s in(9101,9103));jobs.extend((f'HDC26_NATIVE_{s}.json','native_epistemic_fork.py',s,2400,'epistemic')for s in(9111,9113))
  if not full:
   jobs.extend(((f'HDC24_NATIVE_9083.json','native_identity_guard_fork.py',9083,2400,'guard'),(f'HDC30_NATIVE_9083.json','native_peer_phase_fork.py',9083,2400,'peer_phase')))
  for filename,script,seed,minimum,kind in jobs:
   target=root/filename;record=dict(seed=seed,report=filename,kind=kind);report['jobs'].append(record)
   def ok(x):
    if kind=='guard':return verify_fork(x,('identity_context','identity_projected'))
    if kind=='peer_phase':return verify_fork(x,('phase_off','phase_on'))
    if kind=='physical_dht':return bool(x and x.get('status')=='complete'and x.get('root_restored')and not x.get('failure')and 'live_query_shadow'in x)
    if kind=='epistemic':return verify_fork(x,('identity_context','epistemic'),'arms')
    return verify_simple(x)
   if target.exists():
    if ok(state(target)):record['status']='already_complete';save();continue
    record['status']='blocked_existing_partial';save();continue
   if deadline-time.time()<minimum:record['status']='deadline_before_start';report['status']='deadline';save();return
   record.update(status='running',start_epoch=time.time());report['status']='running';save();args=[sys.executable,'-u',str(root/script),'--assets',str(assets),'--out',str(target),'--seed',str(seed)]
   if kind in ('guard','peer_phase'):args+=['--reference',str(root/f'HDC22_NATIVE_{seed}.json')]
   p=subprocess.run(args,check=False);record.update(returncode=p.returncode,end_epoch=time.time(),status='complete'if p.returncode==0 and ok(state(target))else'failed');save()
   if record['status']!='complete':report['status']='running_with_failures';save()
  report['status']='complete' if all(j['status']in ('complete','already_complete')for j in report['jobs'])else'complete_with_failures';save()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--deadline-epoch',type=float,required=True);p.add_argument('--control',type=Path,required=True);p.add_argument('--predecessor',type=Path,required=True);a=p.parse_args();main(a.root.resolve(),a.assets.resolve(),a.deadline_epoch,a.control.resolve(),a.predecessor.resolve())
