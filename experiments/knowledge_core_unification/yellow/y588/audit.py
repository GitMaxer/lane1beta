"""Independent actual partial-router safety pilot; prior Y579 native raw parity."""
import sys,json,hashlib,statistics
from pathlib import Path
from collections import Counter
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y588.prefix import verify,match
from experiments.knowledge_core_unification.yellow.y579 import audit as audit579

def same(a,b):return digest(a)==digest(b)
def owner_normal(o):
 # Only omit owner-scoped receipt identities, never packed tensor SHA,
 # branch decision/transition, input/pool/tree or native snapshot pins.
 if isinstance(o,list):return [owner_normal(v) for v in o]
 if not isinstance(o,dict):return o
 transient={'owner_sha','scope_sha','local_receipt_sha','observation_sha','stage_sha','approval_sha','current_sha'}
 receipt_hash=('physical_authority' in o or 'scope_sha' in o) and 'data' not in o
 return {k:owner_normal(v) for k,v in o.items() if k not in transient and not (k=='sha' and receipt_hash)}
def qualified_same(a,b):return same(owner_normal(a),owner_normal(b))
def audit(path,prior):
 old=json.loads(prior.read_bytes());new=json.loads(path.read_bytes());assert old['seed']==new['seed']==28471 and old['status']=='complete'
 if new['status']!='complete':return dict(status=new['status'],seed=28471,raw_sha=hashlib.sha256(path.read_bytes()).hexdigest(),error=new.get('error'),physical_ticks_recorded=new['physical_ticks'],preview_ticks_recorded=new['preview_ticks'],partial_completed_records=new.get('partial_calls',0),failed_arm=new.get('failed_arm'),authority=False)
 a=audit579.audit(path);b=audit579.audit(prior);assert a['committed']==b['committed'] and a['speculative']==b['speculative']
 for k in ('training_ticks','warmup','extra_prep','prep_before_weight','prep_after_weight','rest_clock','rest_rng','frozen_weight_sha','trees','capacities'):assert same(old[k],new[k]),k
 l,r=old['sources'][0],new['sources'][0];assert set(l['arms'])==set(r['arms']);assert all(same(l[k],r[k]) for k in ('source_pin','h_sha','source','initial_chemistry','perturbed_chemistry','base_geometry','base_plan','base_codecs','remap_geometry','remap_plan','remap_codecs'))
 out=dict(seed=28471,status='complete',raw_sha=a['raw_sha'],prior_sha=b['raw_sha'],committed=a['committed'],speculative=a['speculative'],full_shadow_controls=0,partial_attempts=0,full_router_receipts=0,actual_raw_parity=0,candidate_raw_parity=0,arms={});all_partial=[];all_full=[];all_wall=[]
 for label,oa in l['arms'].items():
  na=r['arms'][label];assert all(same(oa[k],na[k]) for k in ('mode','status','terminal','route_ticks','preview_ticks','spent','cursor','chain','h_unchanged','field','start'))
  if label.startswith('joint'):assert all(same(oa[k],na[k]) for k in ('counts','tonic_spent_units'))
  c=Counter();partial=[];full=[];wall=[]
  for x,y in zip(oa['records'],na['records'],strict=True):
   p=y['router_prefix'];rr=p['route'];assert verify(rr) and p['partial_attempts']==1 and p['full_native_ticks']==0 and p['physical_authority'] is False and p['restored_owner_exact'] and p['torn_latch_restored'] and not any(p['local_calls'].values());assert p['snapshot_sha']==y['snapshot_sha'] and p['owner_before']==dict(owner=y['pre_sha'],rng=y['pre_rng'],clock=[rr['tick'][0]-1]*2,weight=new['frozen_weight_sha'],h_sha=r['h_sha'],source_pin=r['source_pin'])
   assert p['partial_seconds']>=0 and p['wall_seconds']>=p['partial_seconds'];partial.append(p['partial_seconds']);wall.append(p['wall_seconds'])
   assert all(same(x[k],y[k]) for k in ('pre_chemistry','safe','pre_rng','snapshot_sha','lazy','selected','receipt','branch_rows','measured_branch'))
   if label.startswith('joint'):
    assert all(qualified_same(x[k],y[k]) for k in ('local_rows','stock_rows','joint_local_group')) and all(same(x[k],y[k]) for k in ('actual_tonic_units','group_scope','shared'))
   else:assert same(x['local_rows'],y['local_rows'])
   c['actual_raw_parity']+=1
   xs=x['shadow'];ys=y['shadow'];assert all(same(xs[k],ys[k]) for k in ('raw','sha','restored','physical_authority')) if not label.startswith('joint') else qualified_same(xs,ys);c['full_shadow_controls']+=1
   if label.startswith('joint'):
    for u,v in zip(x['candidates'],y['candidates'],strict=True):assert qualified_same(u,v);c['candidate_raw_parity']+=1+int(v['active_preview'] is not None)
    expected=['shadow']+[z for v in y['candidates'] for z in (['stock_probe','active_preview'] if v['active_preview'] is not None else ['stock_probe'])]+['committed']
   else:
    for u,v in zip(x['candidates'],y['candidates'],strict=True):assert same(u,v);c['candidate_raw_parity']+=1
    expected=['preview']*(1+len(y['candidates']))+['committed']
   observed=y['router_observations'];assert [o['phase'] for o in observed]==expected
   for o in observed:
    assert match(rr,o['route']) and o['counts']['column']==len(rr['active']) and o['counts']['dendrite']==len(rr['active']) and o['counts']['pyr']==len(rr['active']) and o['counts']['mesh']==1 and o['native_seconds']>=0
   full.append(observed[0]['native_seconds']);c['full_router_receipts']+=len(observed);c['partial_attempts']+=1
  assert c['partial_attempts']==na['route_ticks'] and c['full_router_receipts']==na['route_ticks']+na['preview_ticks']
  out['arms'][label]=dict(counts=dict(c),partial_native_seconds=sum(partial),partial_full_guard_seconds=sum(wall),full_shadow_native_seconds=sum(full),old_full_trial_wall=oa['wall'],new_full_trial_plus_prefix_wall=na['wall'],field=na['field']['status'],route_ticks=na['route_ticks'],preview_ticks=na['preview_ticks'])
  for k,v in c.items():out[k]+=v
  all_partial.extend(partial);all_full.extend(full);all_wall.extend(wall)
 assert out['partial_attempts']==new['partial_calls']==out['full_shadow_controls'] and out['full_router_receipts']==out['actual_raw_parity']+out['candidate_raw_parity']+out['full_shadow_controls']
 out.update(partial_native_seconds=sum(all_partial),full_shadow_native_seconds=sum(all_full),partial_full_guard_seconds=sum(all_wall),partial_native_median_seconds=statistics.median(all_partial),full_shadow_native_median_seconds=statistics.median(all_full),partial_full_guard_median_seconds=statistics.median(all_wall),optimization_admitted=False,scope='safety pilot retaining all original full physical shadows; no shadow omission or real speed improvement claim')
 return out
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
