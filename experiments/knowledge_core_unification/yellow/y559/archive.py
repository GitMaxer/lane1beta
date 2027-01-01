"""Actual Y533/Y545 current comparator receipt audit; no native computation,
no reinterpretation of missing peers or cross-action joins, no raw publication.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
import numpy as np
from experiments.knowledge_core_unification.yellow.y559.joint import *
from experiments.knowledge_core_unification.yellow.y501.tonic import verify as verify_y501,after_local,plan as local_y501,Limits,units
from experiments.knowledge_core_unification.yellow.y485.online import event_pair
ARCHIVES=(('Y533',28223),('Y533',28227),('Y545',28301),('Y545',28303),('Y545',28307))
CAPS=(0,256,512,768,1536,3072)
def blank():return dict(candidates=0,local_receipts=0,unknown_slots=0,stock_existing=0,active_minimum=0,local_refusals=0,observed_both=0,requested_both=0,actual_local_replay=0,actual_group_root_replay=0,native_candidate_positive_zones=0,local_ready_without_current_mesh=0,all_zone_unknown_checks=0)
def capblank():return dict(panels=0,full=0,partial=0,refused=0,budget_blocked_subset=0,selected_obligations=0,selected_units=0,greedy_order_disagrees=0,greedy_ascending_more_units_equal_cardinality=0,greedy_descending_more_units_equal_cardinality=0,greedy_ascending_lost_cardinality=0,greedy_descending_lost_cardinality=0,ascending_units_saved=0,descending_units_saved=0)
def arms(doc):
 for a in doc['attempts']:
  if 'arms' in a:
   for mode,r in a['arms'].items():yield a['source'],'fixed',mode,r
  else:
   for name,v in a['representations'].items():
    for mode,r in v['arms'].items():yield a['source'],name,mode,r
def audit(stage,seed,path):
 doc=json.loads(path.read_bytes());require(doc['seed']==seed,'actual fixed archived owner');st=blank();bycap={str(x):capblank() for x in CAPS};scope_pins=[]
 if doc['status']!='complete':
  require(not doc['attempts'] and not doc['preview_ticks'],'explicit pre-carrier refusal only');return dict(stage=stage,seed=seed,status=doc['status'],archive_sha=sha256(path.read_bytes()).hexdigest(),counts=st,caps=bycap)
 for source,representation,mode,arm in arms(doc):
  group_spent=0
  for row in arm['records']:
   actual=row['receipt'];tick=actual['decision']['tick']
   for c in row['candidates']:
    raw=c['raw'];rec=raw['receipt'];decision=rec['decision'];require(c['sha']==digest(raw) and decision['sha']==digest({k:v for k,v in decision.items() if k!='sha'}) and decision['tick']==tick and rec['frame']['tick']==tick,'actual speculative current raw action pin')
    restored=c['restored'];g=row['group_verified'];require(restored['snapshot_sha']==row['snapshot_sha'] and restored['rng']==row['pre_rng'] and restored['clock']==[tick-1]*2 and restored['same_life'] is True and g['sha']==row['pre_sha'] and g['snapshot_sha']==row['snapshot_sha'] and g['rng']==row['pre_rng'] and g['clock']==[tick-1]*2 and g['source_unchanged'] is True,'exact owner-local current native root group')
    scope=Scope(row['pre_sha'],row['snapshot_sha'],decision['sha'],tick,2,'observed_current');scope_pins.append(scope.identity);req=tuple(c['subset']);require(req==tuple(z for z,b in enumerate(decision['batches']) if b is not None),'same actual planned subset')
    o=[];ll=[];charges=[];reference=[]
    for z,l in enumerate(raw['local_rows']):
     if l is None or l['plan'] is None:
      o.append(None);ll.append(LocalLimits());reference.append(None);continue
     p=l['plan'];verify_y501(p);require(p['tick']==tick and p['zone']==z and p['chem']==l['actual_chem'] and l['tick']==[tick,tick] and z in req,'actual same action local comparator receipt')
     actual_t=unpack(l['actual_tonic_arg']).reshape(-1).astype('f4');actual_s=unpack(l['native_s']).reshape(-1)>0;actual_g=unpack(l['native_v_s_pre_reset']).reshape(-1).astype('f4')-unpack(l['native_theta_eff']).reshape(-1).astype('f4')
     after=after_local(p,actual_t,actual_s,actual_g);require(digest(after)==digest(l['after']),'actual native local output replay')
     if after['actual_extra_units'] is None:raise ValueError('missing exact represented actual dose')
     charges.append((p['spent_before_units'],after['actual_extra_units']))
     gap=unpack(p['gap']);slope=unpack(p['slope']);eligible=unpack(p['eligible']);stock=unpack(p['stock_spike']);lim=Limits(**p['limits'])
     o.append(observation(scope,z,gap,slope,eligible,stock,p['chem'],p['sha']));ll.append(LocalLimits(lim.min_spikes,lim.max_spikes,units(lim.per_cell_cap)-units(1.5),units(lim.per_call_extra)))
     reference.append(local_y501(gap,slope,eligible,stock,chem=p['chem'],tick=tick,zone=z,limits=lim,spent_units=0,mode='active'));st['local_receipts']+=1;st['actual_local_replay']+=1
    current=group_spent
    for before,cost in sorted(charges):require(before==current,'actual sequential current local cumulative budget provenance');current+=cost
    require(current==raw['tonic_spent_units'] and current-group_spent==c['cost_tonic'],'actual cumulative candidate charge')
    st['candidates']+=1;st['actual_group_root_replay']+=1;st['unknown_slots']+=sum(v is None for v in o);st['observed_both']+=all(v is not None for v in o);st['requested_both']+=len(req)==2
    # Compare each exact local minimum independent of shared budget against old
    # Y501 compatibility mode (all-zone chemistry, no prior spent). Physical
    # comparator observations may depend on sequential native call/action.
    top=allocate(scope,o,req,ll,SharedLimits(6144,6144,0,'all_zones'));ev=event_pair(rec['frame'],tick)
    for z,p in enumerate(reference):
     if p is None:continue
     l=top['local'][z];expected='active_minimum' if p['status']=='active_planned' else 'stock_existing' if p['reason']=='stock_existing_spikes' and p['status']=='stock' else 'refused'
     require(l['status']==expected and (not l['ready'] or np.array_equal(unpack(l['steps']),unpack(p['steps'])) and l['cost_units']==p['extra_units']),'exact Y501 current local minimum compatibility')
     st['stock_existing']+=l['status']=='stock_existing';st['active_minimum']+=l['status']=='active_minimum';st['local_refusals']+=l['status']=='refused';st['native_candidate_positive_zones']+=ev[z];st['local_ready_without_current_mesh']+=l['ready'] and not ev[z]
    # Explicit all-zone request can report unknown peer but never synthesize it.
    allr=allocate(scope,o,(0,1),ll,SharedLimits(1536,6144,group_spent,'all_zones'));require(all(o[z] is not None for z in allr['selected']),'missing actual peer never selected');st['all_zone_unknown_checks']+=any(v is None for v in o)
    for cap in CAPS:
     limits=SharedLimits(cap,6144,group_spent,'all_zones');r=allocate(scope,o,req,ll,limits);verify(r,scope,o,req,ll,limits);x=bycap[str(cap)];x['panels']+=1;x['full']+=r['status']=='full_local_conditional';x['partial']+=r['status']=='partial_local_conditional';x['refused']+=r['status']=='refused_local';x['budget_blocked_subset']+=any(q['status']=='joint_budget_refusal' for q in r['subsets']);x['selected_obligations']+=len(r['selected']);x['selected_units']+=r['selected_units'];asc=greedy(r,list(req));desc=greedy(r,list(reversed(req)));x['greedy_order_disagrees']+=asc!=desc
     for name,v in [('ascending',asc),('descending',desc)]:
      require(len(v['subset'])<=len(r['selected']) and (len(v['subset'])<len(r['selected']) or v['units']>=r['selected_units']),'exact global frontier dominates detached sequential allocation')
      if len(v['subset'])<len(r['selected']):x[f'greedy_{name}_lost_cardinality']+=1
      elif v['units']>r['selected_units']:x[f'greedy_{name}_more_units_equal_cardinality']+=1;x[f'{name}_units_saved']+=v['units']-r['selected_units']
   group_spent=row['tonic_spent_units']
 return dict(stage=stage,seed=seed,status='complete',archive_sha=sha256(path.read_bytes()).hexdigest(),scope_sha=digest(scope_pins),counts=st,caps=bycap,scope_limit='two-zone archived actual sequential same root/action comparator receipts, conditional flag only; no N3/4 native observations synthesized')
def main():
 p=argparse.ArgumentParser();p.add_argument('--y533',type=Path,required=True);p.add_argument('--y545',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[audit(s,n,(a.y533 if s=='Y533' else a.y545)/f'{n}.json') for s,n in ARCHIVES];total=blank();caps={str(x):capblank() for x in CAPS}
 for r in rows:
  for k,v in r['counts'].items():total[k]+=v
  for c,v in r['caps'].items():
   for k,x in v.items():caps[c][k]+=x
 result=dict(actual_native_ticks_added=0,archives=rows,counts=total,caps=caps);a.out.write_text(json.dumps(result,indent=2));print(json.dumps(dict(counts=total,caps=caps)))
if __name__=='__main__':main()
