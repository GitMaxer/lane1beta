"""Independent same-owner ABBA adjacent-root reuse timing and exact parity."""
import sys,json,hashlib,statistics,importlib.util
from pathlib import Path
from dataclasses import asdict
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build
from experiments.knowledge_core_unification.yellow.y485.online import digest

def load(name,p):
 spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
base=load('audit_stock599',Path(__file__).parent.parent/'y592'/'audit_stock.py')
ORDER=[['A1',False],['B1',True],['B2',True],['A2',False]]
def same(a,b):return digest(a)==digest(b)
def counts(v):
 groups=len(v['records']);skips=sum(r['empty_frontier'] is not None for r in v['records']);previews=v['preview_ticks'];reuse=sum(r['boundary_reuse_in'] is not None for r in v['records'])
 return dict(owner_hash=2*groups+skips-reuse,snapshot_export=2*groups+previews,snapshot_hash=2*groups+previews,rng_pin=2*groups+skips+previews-reuse,learned_pin=groups+2*skips-reuse,source_check=groups+2*skips-reuse,reused=reuse)
def audit(path,prior):
 b=path.read_bytes();doc=json.loads(b);old=json.loads(prior.read_bytes());assert doc['seed']==old['seed']==28471 and old['status']=='complete' and doc['order']==ORDER
 if doc['status']!='complete':return dict(status=doc['status'],raw_sha=hashlib.sha256(b).hexdigest(),error=doc.get('error'),physical_ticks_recorded=doc['physical_ticks'],preview_ticks_recorded=doc['preview_ticks'],failed_arm=doc.get('failed_arm'),authority=False)
 for k in ('training_ticks','warmup','extra_prep','prep_before_weight','prep_after_weight','rest_clock','rest_rng','frozen_weight_sha','trees','capacities'):assert same(doc[k],old[k]),k
 src=old['sources'][0];assert all(same(doc[k],src[j]) for k,j in [('source','source'),('source_pin','source_pin'),('h_sha','h_sha'),('initial_chemistry','initial_chemistry'),('perturbed_chemistry','perturbed_chemistry'),('geometry','base_geometry'),('plan','base_plan'),('codecs','base_codecs')]);prior_arm=src['arms']['frozen_map']
 w=world(28471+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=28471);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',doc['source'],'patient'));assert q.packet.source_pin==doc['source_pin'] and q.packet.h_sha==doc['h_sha']
 tt=[tree(t) for t in doc['trees']];g=choose(q.packet.h()>0,tuple(doc['capacities']),safety(doc['initial_chemistry']),active_cap=2);cs,p=build(q,m,g,tt);assert eq(asdict(g),doc['geometry']) and eq(asdict(p),doc['plan']) and eq([asdict(c) if c else None for c in cs],doc['codecs'])
 out=dict(seed=28471,status='complete',raw_sha=hashlib.sha256(b).hexdigest(),prior_sha=hashlib.sha256(prior.read_bytes()).hexdigest(),order=ORDER,arms={});tc=60;ts=0;ref=None
 for label,reuse in ORDER:
  v=doc['arms'][label];assert v['reuse']==reuse;u=base.audit_arm(doc,q,m,g,cs,p,'correct',v);tc+=u['committed'];ts+=u['speculative']
  assert all(same(v[k],prior_arm[k]) for k in ('mode','status','terminal','route_ticks','preview_ticks','spent','cursor','chain','h_unchanged','field','start'))
  if ref is None:ref=v
  assert v['baseline']==ref['baseline'];assert v['boundary_counts']==counts(v);assert all(t>=0 for t in v['boundary_seconds'].values()) and sum(v['boundary_seconds'].values())<=v['wall'] and v['full_arm_wall']>=v['wall']
  assert v['boundary_counts']['reused']==(54 if reuse else 0);epoch=0;carry=None;prior_parity=0;actual_pair_parity=0
  for i,(r,o,f) in enumerate(zip(v['records'],prior_arm['records'],ref['records'],strict=True)):
   assert all(same(r[k],o[k]) for k in ('pre_chemistry','safe','pre_rng','snapshot_sha','lazy','selected','receipt','branch_rows','local_rows','measured_branch','shadow','candidates'));prior_parity+=1
   assert all(same(r[k],f[k]) for k in ('pre_chemistry','safe','pre_sha','pre_rng','snapshot_sha','lazy','selected','receipt','branch_rows','local_rows','measured_branch','shadow','candidates','group_verified','empty_frontier','post_empty_commit'));actual_pair_parity+=1
   inc=r['boundary_reuse_in'];exc=r['boundary_reuse_out'];assert same(inc,carry)
   if inc is not None:
    assert inc['physical_authority'] is False and inc['scope']=='same_stack_adjacent_post_pre' and inc['sha']==digest({k:x for k,x in inc.items() if k!='sha'}) and inc['mutation_epoch']==epoch and inc['plan_sha']==p.identity and inc['chain_sha']==r['receipt']['decision']['prior_chain'] and inc['next_tick']==r['receipt']['frame']['tick'] and inc['source_pin']==q.packet.source_pin and inc['h_sha']==q.packet.h_sha and same(inc['group'],r['group_verified'])
   epoch+=2*(int(r['shadow'] is not None)+len(r['candidates']))+1
   if exc is not None:
    assert reuse and r['empty_frontier'] is not None and i+1<len(v['records']) and v['records'][i+1]['empty_frontier'] is not None and exc['mutation_epoch']==epoch and exc['next_tick']==r['receipt']['frame']['tick']+1 and exc['chain_sha']==r['receipt']['chain'];g0=exc['group'];post=r['post_empty_commit'];assert all(same(g0[k],post[k]) for k in ('sha','weight','rng','clock','source_unchanged','same_life')) and g0['snapshot_sha']==v['records'][i+1]['snapshot_sha']
   carry=exc
  assert carry is None
  out['arms'][label]=dict(reuse=reuse,committed=u['committed'],speculative=u['speculative'],empty_frontier_commits=u['empty_frontier_commits'],actual_pair_parity=actual_pair_parity,prior_actual_raw_parity=prior_parity,boundary_counts=v['boundary_counts'],boundary_seconds=v['boundary_seconds'],loop_wall=v['wall'],full_arm_wall=v['full_arm_wall'],field=u['field'])
 assert tc==doc['physical_ticks'] and ts==doc['preview_ticks'];out.update(committed=tc,speculative=ts,partial_attempts=0)
 A=[out['arms'][k] for k in ('A1','A2')];B=[out['arms'][k] for k in ('B1','B2')];out['paired_differences']={k:[a[k]-b[k] for a,b in zip(A,B)] for k in ('loop_wall','full_arm_wall')};out['median_boundary_seconds']={k:dict(A=statistics.median(v['boundary_seconds'][k] for v in A),B=statistics.median(v['boundary_seconds'][k] for v in B)) for k in A[0]['boundary_seconds']}
 return out
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
