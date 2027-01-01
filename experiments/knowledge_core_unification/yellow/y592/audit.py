"""Independent exact pre-router empty frontier bypass and prior actual parity."""
import sys,json,hashlib,collections,importlib.util
from pathlib import Path
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y592.audit_stock import audit_arm
from experiments.knowledge_core_unification.yellow.y592.audit_joint import joint_audit

def load(name,p):
 spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
base=load('audit579',Path(__file__).parent.parent/'y579'/'audit.py')
# Pure audit only, reuse owner-reference normalization from actual Y588 cross-process replay.
# Replicate exact whitelist here to avoid importing new native code.
def same(a,b):return digest(a)==digest(b)
def owner_normal(o):
 if isinstance(o,list):return [owner_normal(v) for v in o]
 if not isinstance(o,dict):return o
 transient={'owner_sha','scope_sha','local_receipt_sha','observation_sha','stage_sha','approval_sha','current_sha'}
 receipt_hash=('physical_authority' in o or 'scope_sha' in o) and 'data' not in o
 return {k:owner_normal(v) for k,v in o.items() if k not in transient and not (k=='sha' and receipt_hash)}
def qsame(a,b):return same(owner_normal(a),owner_normal(b))

def audit(path,prior):
 old=json.loads(prior.read_bytes());new=json.loads(path.read_bytes());assert old['seed']==new['seed']==28471 and old['status']=='complete'
 if new['status']!='complete':return dict(status=new['status'],seed=28471,raw_sha=hashlib.sha256(path.read_bytes()).hexdigest(),error=new.get('error'),physical_ticks_recorded=new['physical_ticks'],preview_ticks_recorded=new['preview_ticks'],skips_completed=new.get('empty_frontier_skips',0),failed_arm=new.get('failed_arm'),authority=False)
 b=base.audit(prior);base.audit_arm=audit_arm;base.joint_audit=joint_audit;a=base.audit(path)
 assert a['committed']==b['committed'] and a['speculative']<=b['speculative'];assert all(same(old[k],new[k]) for k in ('training_ticks','warmup','extra_prep','prep_before_weight','prep_after_weight','rest_clock','rest_rng','frozen_weight_sha','trees','capacities'))
 l,r=old['sources'][0],new['sources'][0];assert set(l['arms'])==set(r['arms']);assert all(same(l[k],r[k]) for k in ('source_pin','h_sha','source','initial_chemistry','perturbed_chemistry','base_geometry','base_plan','base_codecs','remap_geometry','remap_plan','remap_codecs'))
 out=dict(seed=28471,status='complete',raw_sha=a['raw_sha'],prior_sha=b['raw_sha'],actual_committed=a['committed'],prior_speculative=b['speculative'],actual_speculative=a['speculative'],actual_raw_parity=0,candidate_raw_parity=0,retained_shadow_parity=0,empty_frontier_skips=0,arms={});
 for label,oa in l['arms'].items():
  na=r['arms'][label];assert all(same(oa[k],na[k]) for k in ('mode','status','terminal','route_ticks','spent','cursor','chain','h_unchanged','field','start'))
  if label.startswith('joint'):assert all(same(oa[k],na[k]) for k in ('tonic_spent_units',))
  c=collections.Counter();
  for x,y in zip(oa['records'],na['records'],strict=True):
   assert all(same(x[k],y[k]) for k in ('pre_chemistry','safe','pre_rng','snapshot_sha','lazy','selected','receipt','branch_rows','measured_branch'))
   if label.startswith('joint'):assert all(qsame(x[k],y[k]) for k in ('local_rows','stock_rows','joint_local_group')) and all(same(x[k],y[k]) for k in ('actual_tonic_units','shared'))
   else:assert same(x['local_rows'],y['local_rows'])
   c['actual_raw_parity']+=1
   xs=x['shadow'];ys=y['shadow']
   if y['empty_frontier'] is not None:
    assert ys is None and not x['candidates'] and not y['candidates'] and x['selected'] is None and y['selected'] is None and same(xs['raw']['receipt'],y['receipt']);c['empty_frontier_skips']+=1
   else:
    assert all(same(xs[k],ys[k]) for k in ('raw','sha','restored','physical_authority')) if not label.startswith('joint') else qsame(xs,ys);c['retained_shadow_parity']+=1
   if label.startswith('joint'):
    for u,v in zip(x['candidates'],y['candidates'],strict=True):assert qsame(u,v);c['candidate_raw_parity']+=1+int(v['active_preview'] is not None)
   else:
    for u,v in zip(x['candidates'],y['candidates'],strict=True):assert same(u,v);c['candidate_raw_parity']+=1
  assert c['empty_frontier_skips']==oa['preview_ticks']-na['preview_ticks'] and c['actual_raw_parity']==na['route_ticks'] and c['candidate_raw_parity']+c['retained_shadow_parity']==na['preview_ticks']
  out['arms'][label]=dict(counts=dict(c),prior_preview=oa['preview_ticks'],actual_preview=na['preview_ticks'],actual_committed=na['route_ticks'],prior_wall=oa['wall'],new_wall=na['wall'],field=na['field']['status'])
  for k,v in c.items():out[k]+=v
 assert out['empty_frontier_skips']==new['empty_frontier_skips']==out['prior_speculative']-out['actual_speculative'] and out['actual_raw_parity']+60==out['actual_committed']
 out.update(scope='actual empty pre-router frontier shadow omission; no partial computation; no positive authority or skipped clock',partial_attempts=0,base_audit=a)
 return out
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
