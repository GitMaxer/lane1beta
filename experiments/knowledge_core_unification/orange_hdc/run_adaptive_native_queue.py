"""Contingent native continuation after completed identity common-A forks.
Prioritize retention guard only if independent identity-only runs fail full
A/B gate; then mixed-length STOP and explicit source-availability abstention.
Start-admission is cutoff-bounded, no source changes or external commits.
"""
import argparse,json,sys,time,subprocess,fcntl,os
from native_deadline_child import run_until_deadline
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
  # Wave7 independently supports actual awake benefit rehearsal; prioritize
  # already-preregistered physical DHT/boot and HDC70 fresh seeds before
  # repeated experimental guards. No active predecessor is interrupted.
  jobs=[(f'HDC27_NATIVE_{s}.json','native_dht_live_probe.py',s,1200,'physical_dht')for s in(9121,9123)]
  jobs.append(('HDC54_NATIVE_9341.json','native_init_flat_parity.py',9341,1800,'boot_parity'))
  # Actual HDC22 8921 B1 acquired all A/B, B3 loses old with prefix
  # intrusion. Test redundant projector credit at matched physical exposure first.
  jobs.append(('HDC100_NATIVE_8921.json','native_acquisition_stop_fork.py',8921,2400,'acquisition_stop'))
  # Exact source-private native W isolates projector interference from physical
  # owner drift; component parity passed, actual full Flat remains untested.
  jobs.append(('HDC107_NATIVE_8921.json','native_source_synaptic_bank_fork.py',8921,3600,'source_synaptic_bank'))
  if not full:jobs.append(('HDC86_NATIVE_8921.json','native_phase_slab_fork.py',8921,3600,'phase_slab'))
  # Native explicit unknown remains completely unqualified; independent
  # epistemic source stamp component preflight now passed. Allocate one early
  # actual run with conservative 75-minute admission, before more geometry.
  jobs.append(('HDC26_NATIVE_9111.json','native_epistemic_fork.py',9111,4500,'epistemic'))
  jobs.append(('HDC70_NATIVE_9501.json','native_rehearsal_fork.py',9501,3600,'rehearsal'))
  # HDC115 actual positive late-credit dose, independent 9081 was not eligible
  # for complete acquisition stop. Finer fixed margin preserves correction.
  jobs.append(('HDC116_NATIVE_9081.json','native_late_margin_fork.py',9081,2400,'late_margin'))
  # Frozen train-only discrepancy mask has positive independent geometry and
  # actual same-hop source/transpose preflight, not new behavior evidence.
  jobs.append(('HDC103_NATIVE_8921.json','native_balanced_identity_fork.py',8921,2400,'balanced_identity'))
  def observed_early_gate(result):
   # Retrospective eligibility only from already observed B1 TRAIN rows;
   # actual current fact gate remains independently requalified inside HDC100.
   if not result.get('A_gate',{}).get('full'):return False
   rows=result['B_arms']['identity_context']['evaluations']['B1']
   train=result['A']+result['B']
   return all(rows[s]['correct']and rows[s]['finish']=='learned_eos'and rows[s]['preparation'][0]['bound']
              and all(q['eventful']and q.get('target')==q['winner']and q.get('target_margin',0)>0 for q in rows[s]['rows'])for s in train)
  eligible=[s for s in(9081,9083)if observed_early_gate(results[s])]
  report['acquisition_stop_independent_observed_B1_eligible']=eligible
  if eligible:
   s=eligible[0];jobs.append((f'HDC100_NATIVE_{s}.json','native_acquisition_stop_fork.py',s,2400,'acquisition_stop'))
  # Independent source-bank causal test does not require successful joint B1.
  if results[9081].get('A_gate',{}).get('full'):
   jobs.append(('HDC107_NATIVE_9081.json','native_source_synaptic_bank_fork.py',9081,3600,'source_synaptic_bank'))
  if not full:jobs.append(('HDC86_NATIVE_9081.json','native_phase_slab_fork.py',9081,3600,'phase_slab'))
  jobs.append(('HDC70_NATIVE_9503.json','native_rehearsal_fork.py',9503,3600,'rehearsal'))
  if not full:
   jobs.extend((f'HDC73_NATIVE_{s}.json','native_simplex_mesh_fork.py',s,3600,'simplex_mesh')for s in(9531,9533))
   for seed in(8921,9081):jobs.append((f'HDC24_NATIVE_{seed}.json','native_identity_guard_fork.py',seed,2400,'guard'))
   for seed in(8921,9081):jobs.append((f'HDC30_NATIVE_{seed}.json','native_peer_phase_fork.py',seed,2400,'peer_phase'))
  else:report['guard_skipped']='independent identity-only gate full';save()
  if not full:jobs.append(('HDC50_NATIVE_8921.json','native_peer_slab_fork.py',8921,3600,'peer_slab'))
  jobs.append(('HDC33_MECHANICAL_9153.jsonl','run_tagged_native_map.py',9153,1200,'tagged_mechanical'))
  jobs.extend((f'HDC25_NATIVE_{s}.json','native_phase_probe.py',s,1800,'phase')for s in(9101,9103));jobs.append(('HDC26_NATIVE_9113.json','native_epistemic_fork.py',9113,4500,'epistemic'))
  if not full:jobs.append(('HDC50_NATIVE_9081.json','native_peer_slab_fork.py',9081,3600,'peer_slab'))
  jobs.append(('HDC54_NATIVE_9343.json','native_init_flat_parity.py',9343,1800,'boot_parity'))
  jobs.append(('HDC33_NATIVE_9153.jsonl','run_tagged_native_map.py',9153,3600,'tagged_full'))
  if not full:
   jobs.extend(((f'HDC24_NATIVE_9083.json','native_identity_guard_fork.py',9083,2400,'guard'),(f'HDC30_NATIVE_9083.json','native_peer_phase_fork.py',9083,2400,'peer_phase')))
  for filename,script,seed,minimum,kind in jobs:
   target=root/filename;record=dict(seed=seed,report=filename,kind=kind);report['jobs'].append(record)
   def tagged_terminal(path):
    try:
     with path.open()as f:
      last=None;start=None;restore=0;parity=False
      for line in f:
       last=json.loads(line)
       if last.get('stage')=='start':start=last
       if last.get('stage')=='arm_restored'and start and last.get('owner')==start['owner']and last.get('W')==start['W']and last.get('clock')==0:restore+=1
       if last.get('stage')=='stock_off_parity'and last.get('status')=='PASS':parity=True
      if not last or not parity or restore!=4 or last.get('stage')!='terminal'or last.get('status')not in ('COMPLETE','MECHANICAL_COMPLETE')or last.get('owner')!=start['owner']:return None
      return last
    except (OSError,ValueError,TypeError,KeyError):return None
   if kind=='tagged_full'and tagged_terminal(root/'HDC33_MECHANICAL_9153.jsonl')is None:record['status']='blocked_mechanical';save();continue
   def ok(x):
    if kind.startswith('tagged_'):return bool(tagged_terminal(target))
    if kind=='guard':return verify_fork(x,('identity_context','identity_projected'))
    if kind=='peer_phase':return verify_fork(x,('phase_off','phase_on'))
    if kind=='peer_slab':return verify_fork(x,('slab_stock','slab_current_projection','slab_protected','slab_sham'))
    if kind=='boot_parity':return bool(x and x.get('status')=='complete'and x.get('exact_root_and_physical')and set(x.get('arms',{}))=={'stock','compact'}and all(a.get('root_restored')and not a.get('failure')for a in x['arms'].values()))
    if kind=='late_margin':
     if not x or x.get('status')!='complete'or not x.get('root_restored')or x.get('failure'):return False
     if x.get('qualification')=='NO_A_GATE':return not x.get('B_arms')and x.get('reference_A_exact')
     return verify_fork(x,('late_margin',))and x.get('qualification')=='OBSERVED_FORK'and x.get('reference_A_exact')
    if kind=='source_synaptic_bank':
     if not x or x.get('status')!='complete'or not x.get('root_restored')or x.get('failure'):return False
     if x.get('qualification')=='NO_A_GATE':return not x.get('B_arms')and x.get('reference_A_exact')
     return verify_fork(x,('source_synaptic_bank',))and x.get('qualification')=='OBSERVED_FORK'and x['B_arms']['source_synaptic_bank'].get('repeat_exact')
    if kind=='balanced_identity':
     if not x or x.get('status')!='complete'or not x.get('root_restored')or x.get('failure'):return False
     if x.get('qualification')in ('NO_A_GATE','NO_B_FIT'):return not x.get('B_arms')and x.get('reference_A_exact')
     return verify_fork(x,('balanced_identity',))and x.get('qualification')=='OBSERVED_FORK'and x.get('frozen_fit',{}).get('no_held_fit')
    if kind=='acquisition_stop':
     if not x or x.get('status')!='complete'or not x.get('root_restored')or x.get('failure'):return False
     if x.get('qualification')=='NO_A_GATE':return not x.get('B_arms')and x.get('reference_A_exact')
     return verify_fork(x,('train_gate_zero',))and x.get('qualification')=='OBSERVED_FORK'and x.get('reference_A_exact')and x.get('gate_before_held')
    if kind=='phase_slab':
     if not x or x.get('status')!='complete'or not x.get('root_restored')or x.get('failure'):return False
     if x.get('qualification')=='NO_A_GATE':return not x.get('B_arms')
     return verify_fork(x,('slab_only','phase_slab','sham_slab'))and x.get('qualification')=='OBSERVED_FORK'
    if kind=='simplex_mesh':
     if not x or x.get('status')!='complete'or not x.get('root_restored')or x.get('failure'):return False
     if x.get('qualification')=='NO_A_GATE':return not x.get('B_arms')
     return verify_fork(x,('stock','simplex','common'))and x.get('qualification')=='OBSERVED_FORK'
    if kind=='rehearsal':
     if not x or x.get('status')!='complete'or not x.get('root_restored')or x.get('failure'):return False
     if x.get('qualification')in ('NO_A_GATE','MISSING_ACTUAL_SCORED_SOURCE_POSITIONS'):return not x.get('arms')
     return verify_fork(x,('full','shortlist','risk','random'),'arms')and x.get('selection_before_held_B')and x.get('qualification')=='OBSERVED_FORK'
    if kind=='physical_dht':return bool(x and x.get('status')=='complete'and x.get('root_restored')and not x.get('failure')and 'live_query_shadow'in x)
    if kind=='epistemic':return verify_fork(x,('identity_context','epistemic'),'arms')
    return verify_simple(x)
   if kind=='source_synaptic_bank'and seed!=8921:
    first=state(root/'HDC107_NATIVE_8921.json')
    if not first or first.get('status')!='complete'or first.get('qualification')!='OBSERVED_FORK':record['status']='blocked_first_bank';save();continue
   if kind=='peer_slab':
    # Slab required only if an earlier alternative did not fully preserve both cohorts.
    def full_prior(n,arm):
     z=[state(root/f'HDC{n}_NATIVE_{ss}.json')for ss in (8921,9081)]
     return all(x and x.get('status')=='complete'and x.get('B_arms',{}).get(arm,{}).get('outcome',{}).get('A_retained')==6 and x['B_arms'][arm]['outcome'].get('B_all')==6 for x in z)
    if full_prior(24,'identity_projected') or full_prior(30,'phase_on'):
     record['status']='skipped_full_prior';save();continue
    if seed==9081:
     x=state(root/'HDC50_NATIVE_8921.json')
     if not x or x.get('status')!='complete':record['status']='blocked_slab_first';save();continue
   if target.exists():
    if ok(state(target)):record['status']='already_complete';save();continue
    record['status']='blocked_existing_partial';save();continue
   if deadline-time.time()<minimum:
    record['status']='deadline_before_start';save();continue
   record.update(status='running',start_epoch=time.time());report['status']='running';save();args=[sys.executable,'-u',str(root/script),'--assets',str(assets),'--out',str(target),'--seed',str(seed)]
   if kind in ('guard','peer_phase','peer_slab','phase_slab','acquisition_stop','balanced_identity','source_synaptic_bank','late_margin'):args+=['--reference',str(root/f'HDC22_NATIVE_{seed}.json')]
   env=None
   if kind in ('peer_slab','phase_slab'):
    wave6=os.environ.get('ORANGE_WAVE6_CREDIT')
    if not wave6 or not Path(wave6,'interval_credit.py').is_file():record['status']='blocked_peer_export';save();continue
    env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join([wave6,env.get('PYTHONPATH','')])
   if kind.startswith('tagged_'):
    repo=root.parents[2];next_native=root.parent/'next_native';blue=os.environ.get('ORANGE_WAVE5_BLUE');
    if not blue or not Path(blue,'run_native.py').is_file():record['status']='blocked_peer_export';save();continue
    env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join([blue,str(next_native),env.get('PYTHONPATH','')]);args+=['--repo',str(repo),'--seconds',str(min(3500,int(deadline-time.time())-60))]
    if kind=='tagged_mechanical':args+=['--mechanical']
   rc,cutoff=run_until_deadline(args,deadline,env)
   record.update(returncode=rc,end_epoch=time.time(),status='cutoff_partial'if cutoff else'complete'if rc==0 and ok(state(target))else'failed');save()
   if cutoff:report['status']='deadline_partial';save();return
   if record['status']!='complete':report['status']='running_with_failures';save()
  report['status']='complete' if all(j['status']in ('complete','already_complete','skipped_full_prior')for j in report['jobs'])else'complete_with_failures';save()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--deadline-epoch',type=float,required=True);p.add_argument('--control',type=Path,required=True);p.add_argument('--predecessor',type=Path,required=True);a=p.parse_args();main(a.root.resolve(),a.assets.resolve(),a.deadline_epoch,a.control.resolve(),a.predecessor.resolve())
