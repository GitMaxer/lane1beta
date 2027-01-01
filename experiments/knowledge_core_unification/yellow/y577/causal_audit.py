"""Reaudit Y572 actual stock-vs-active same-current branch action.
Separate speculative comparisons from actual committed causal witnesses.
No new physical computations and no source, weight or candidate change."""
import json,sys,hashlib
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack,unpair
from experiments.knowledge_core_unification.yellow.y557.plan import events
from experiments.knowledge_core_unification.yellow.y561.staged import verify_prepared,before_apply,after_apply,actual_local_group,Scope
from experiments.knowledge_core_unification.yellow.y572.audit import audit

def equal(a,b):return digest(a)==digest(b)
def compare(c,row):
 a,b=c['stock_probe'],c['active_preview'];assert b is not None
 assert equal(a['scope'],b['scope']) and equal(a['restored'],b['restored']) and a['scope']['root_sha']==row['snapshot_sha'] and a['scope']['owner_sha']==row['pre_sha']
 u,v=a['raw'],b['raw'];s=u['receipt'];t=v['receipt'];assert equal(s['decision'],t['decision']) and tuple(s['frame']['active'])==tuple(t['frame']['active'])
 prep=c['prepared'];assert verify_prepared(prep) and equal(prep['scope'],a['scope']) and equal(prep['rows'],u['stock_rows'])
 scope=Scope(**a['scope']);zlist=c['subset'];changes=[]
 evs=events(s['frame'],s['frame']['tick'],4,2);evt=events(t['frame'],t['frame']['tick'],4,2)
 exact_branch=equal(s['deliveries'],t['deliveries']) and equal(u['branch_rows'],v['branch_rows'])
 for z in zlist:
  l=u['local_rows'][z];m=v['local_rows'][z]
  if l is None or m is None:
   changes.append(dict(zone=z,matched=False,reason='missing_local'));continue
  # Only qualify strict same native current branch/input/weight/chem/stock comparator.
  same=bool(l['pre'] is not None and m['pre'] is not None and equal(l['pre'],m['pre']) and equal(l['chemistry'],m['chemistry']) and exact_branch)
  if not same:
   changes.append(dict(zone=z,matched=False,reason='actual_branch_or_pre_comparator_changed'));continue
  appr=before_apply(prep,scope,z,m['pre']);assert equal(appr,m['approval'])
  if appr['status']!='conditional_tonic_for_current_native_preview':
   changes.append(dict(zone=z,matched=False,reason='conditional_local_refusal'));continue
  ton=unpack(m['actual_tonic']).reshape(-1);spike=unpack(m['native_s']).reshape(-1)>0;gap=(unpack(m['native_v_s_pre_reset']).astype('f4')-unpack(m['native_theta_eff']).astype('f4')).reshape(-1)
  aft=after_apply(prep,appr,ton,spike,gap);assert equal(aft,m['after'])
  stock_count=int((unpack(l['native_s'])>0).sum());active_count=int(spike.sum())
  changes.append(dict(zone=z,matched=True,units=appr['units'],local_verified=aft['status']=='actual_local_verified',stock_spikes=stock_count,active_spikes=active_count,stock_own_mesh=bool(evs[z]),active_own_mesh=bool(evt[z]),stock_branch_qualified=bool(s['qualified'][z]),active_branch_qualified=bool(t['qualified'][z])))
 return changes

def run(path):
 ar=audit(path);doc=json.loads(path.read_bytes());out=dict(seed=doc['seed'],prior_sha=ar['raw_sha'],added_native_ticks=0,arms={})
 for source in doc['sources']:
  if source['status']!='mapped':continue
  for label in ('joint','joint_sham'):
   arm=source['arms'][label];co=out['arms'].setdefault(label,dict(groups=0,candidate_pairs=0,selected_active=0,zone_comparisons=0,matched=0,unmatched=0,local_verified=0,positive_units=0,stock_zero_to_spike=0,stock_zero_to_own_mesh=0,stock_unqualified_to_branch=0,selected_zero_to_branch=0,selected_zero_spike_to_mesh_and_branch=0,selected_units=0,source_results=[]))
   local=Counter()
   for row in arm['records']:
    co['groups']+=1
    for c in row['candidates']:
     if c['active_preview'] is None:continue
     co['candidate_pairs']+=1
     sel=(row['selected'] is not None and tuple(row['selected'])==tuple(c['subset']) and c['status']=='qualified')
     if sel:
      assert digest({k:row[k] for k in ('receipt','branch_rows','local_rows','measured_branch','stock_rows','joint_local_group','actual_tonic_units','stage_sha')})==c['sha'];co['selected_active']+=1;co['selected_units']+=row['actual_tonic_units']
     for z in compare(c,row):
      co['zone_comparisons']+=1
      if not z['matched']:co['unmatched']+=1;continue
      co['matched']+=1;co['local_verified']+=int(z['local_verified']);co['positive_units']+=int(z['units']>0)
      zero_spike=z['stock_spikes']==0 and z['active_spikes']>0 and z['units']>0 and z['local_verified']
      ev=zero_spike and z['active_own_mesh'] and not z['stock_own_mesh']
      branch=z['active_branch_qualified'] and not z['stock_branch_qualified'] and z['units']>0 and z['local_verified']
      co['stock_zero_to_spike']+=int(zero_spike);co['stock_zero_to_own_mesh']+=int(ev);co['stock_unqualified_to_branch']+=int(branch)
      if sel:
       co['selected_zero_to_branch']+=int(branch);co['selected_zero_spike_to_mesh_and_branch']+=int(ev and branch)
   co['source_results'].append(dict(source=source['source'],field=arm['field']['status'],tonic_units=arm['tonic_spent_units'],committed=arm['route_ticks']))
 return out
if __name__=='__main__':print(json.dumps([run(Path(p)) for p in sys.argv[1:]],indent=2))
