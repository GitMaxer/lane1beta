"""Independent exact fresh frozen AB/BA dual hash boundary integration audit."""
import sys,json,hashlib,statistics,importlib.util,math
from pathlib import Path
from dataclasses import asdict
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y557.plan import build
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y485.online import digest

def load(name,p):
 spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
base=load('audit_stock613',Path(__file__).parent.parent/'y592'/'audit_stock.py')
ORDERS={28651:[['A',False],['B',True]],28653:[['B',True],['A',False]],28657:[['A',False],['B',True]]}
def same(a,b):return digest(a)==digest(b)
def counts(v):
 groups=len(v['records']);skips=sum(r['empty_frontier'] is not None for r in v['records']);previews=v['preview_ticks'];reuse=sum(r['boundary_reuse_in'] is not None for r in v['records'])
 return dict(owner_hash=2*groups+skips-reuse,snapshot_export=2*groups+previews,snapshot_hash=2*groups+previews,rng_pin=2*groups+skips+previews-reuse,learned_pin=groups+2*skips-reuse,source_check=groups+2*skips-reuse,reused=reuse)
def audit(path):
 b=path.read_bytes();doc=json.loads(b);seed=doc['seed'];assert seed in ORDERS and doc['order']==ORDERS[seed]
 if doc['status']!='complete':return dict(seed=seed,status=doc['status'],raw_sha=hashlib.sha256(b).hexdigest(),error=doc.get('error'),physical_ticks_recorded=doc['physical_ticks'],preview_ticks_recorded=doc['preview_ticks'],failed_arm=doc.get('failed_arm'),authority=False)
 assert doc['training_ticks']==20 and len(doc['warmup'])==8 and doc['extra_prep_ticks']==32 and len(doc['extra_prep'])==32 and doc['rest_clock']==[60,60] and doc['prep_after_weight']==doc['frozen_weight_sha']
 ch=doc['initial_chemistry'];pt=doc['perturbed_chemistry'];assert safety(ch)==(True,)*4 and safety(pt)==(False,True,True,True) and pt['atp'][0]==.20 and pt['ado'][0]==.80 and doc['rest_sha']!=doc['perturbed_sha']
 assert all(ch[k]==pt[k] for k in ('tick','phase','global_ado')) and all(ch[k][1:]==pt[k][1:] for k in ('atp','ado'))
 w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);name=sorted(w.states)[1];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));assert doc['source']==name and q.packet.source_pin==doc['source_pin'] and q.packet.h_sha==doc['h_sha']
 tt=[tree(t) for t in doc['trees']];g=choose(q.packet.h()>0,tuple(doc['capacities']),safety(ch),active_cap=2);cs,p=build(q,m,g,tt);assert eq(asdict(g),doc['geometry']) and eq(asdict(p),doc['plan']) and eq([asdict(c) if c else None for c in cs],doc['codecs'])
 assert set(doc['arms'])=={'A','B'};ref=doc['arms']['A'];out=dict(seed=seed,status='complete',raw_sha=hashlib.sha256(b).hexdigest(),order=ORDERS[seed],arms={},blocked_zone_demand=g.demand[0]);tc=60;ts=0
 for label,reuse in ORDERS[seed]:
  v=doc['arms'][label];assert v['reuse']==reuse;u=base.audit_arm(doc,q,m,g,cs,p,'correct',v);tc+=u['committed'];ts+=u['speculative']
  assert all(same(v[k],ref[k]) for k in ('baseline','mode','status','terminal','route_ticks','preview_ticks','spent','cursor','chain','h_unchanged','field','start'));assert v['records'][0]['pre_chemistry']==pt
  assert v['boundary_counts']==counts(v);assert all(t>=0 and math.isfinite(t) for t in v['boundary_seconds'].values()) and sum(v['boundary_seconds'].values())<=v['wall'] and v['full_arm_wall']>=v['wall']
  epoch=0;carry=None;parity=0;hrows=iter(v['full_hash_receipts']);all_hashes=[]
  def check_hash(role,i,want):
   z=next(hrows);assert z['role']==role and z['index']==i and z['sha']==z['reference_sha']==want and z['backend'] in ('c_exact','reference_unsupported') and z['physical_authority'] is False
   assert all(z[k]>=0 and math.isfinite(z[k]) for k in ('export_seconds','c_seconds','reference_seconds'));all_hashes.append(z)
  for i,(r,f) in enumerate(zip(v['records'],ref['records'],strict=True)):
   assert all(same(r[k],f[k]) for k in ('pre_chemistry','safe','pre_sha','pre_rng','snapshot_sha','lazy','selected','receipt','branch_rows','local_rows','measured_branch','shadow','candidates','group_verified','empty_frontier','post_empty_commit'));parity+=1
   inc=r['boundary_reuse_in'];exc=r['boundary_reuse_out'];assert same(inc,carry)
   if inc is not None:
    assert inc['physical_authority'] is False and inc['scope']=='same_stack_adjacent_post_pre' and inc['sha']==digest({k:x for k,x in inc.items() if k!='sha'}) and inc['mutation_epoch']==epoch and inc['plan_sha']==p.identity and inc['chain_sha']==r['receipt']['decision']['prior_chain'] and inc['next_tick']==r['receipt']['frame']['tick'] and inc['source_pin']==q.packet.source_pin and inc['h_sha']==q.packet.h_sha and same(inc['group'],r['group_verified'])
   else:check_hash('pre',i,r['pre_sha'])
   epoch+=2*(int(r['shadow'] is not None)+len(r['candidates']))+1
   check_hash('final',i,r['group_verified']['sha'])
   if r['empty_frontier'] is not None:check_hash('post',i,r['post_empty_commit']['sha'])
   if exc is not None:
    assert reuse and r['empty_frontier'] is not None and i+1<len(v['records']) and v['records'][i+1]['empty_frontier'] is not None and exc['mutation_epoch']==epoch and exc['next_tick']==r['receipt']['frame']['tick']+1 and exc['chain_sha']==r['receipt']['chain'];g0=exc['group'];post=r['post_empty_commit'];assert all(same(g0[k],post[k]) for k in ('sha','weight','rng','clock','source_unchanged','same_life')) and g0['snapshot_sha']==v['records'][i+1]['snapshot_sha']
   carry=exc
  assert carry is None and next(hrows,None) is None and len(all_hashes)==v['boundary_counts']['owner_hash']
  subt={k:sum(z[k] for z in all_hashes) for k in ('export_seconds','c_seconds','reference_seconds')};assert sum(subt.values())<=v['boundary_seconds']['owner_hash'];out['arms'][label]=dict(reuse=reuse,committed=u['committed'],speculative=u['speculative'],empty_frontier_commits=u['empty_frontier_commits'],actual_pair_parity=parity,full_hash_reference_parity=len(all_hashes),final_full_hash_reference_parity=len(v['records']),c_exact=sum(z['backend']=='c_exact' for z in all_hashes),fallback=sum(z['backend']!='c_exact' for z in all_hashes),boundary_counts=v['boundary_counts'],boundary_seconds=v['boundary_seconds'],owner_hash_components=subt,per_call_hash_medians=dict(c=statistics.median(z['c_seconds'] for z in all_hashes),reference=statistics.median(z['reference_seconds'] for z in all_hashes)),loop_wall=v['wall'],full_arm_wall=v['full_arm_wall'],field=u['field'],support=u['observed'],required=u['required'],hash_receipts_sha=digest(all_hashes))
 assert tc==doc['physical_ticks'] and ts==doc['preview_ticks'];out.update(committed=tc,speculative=ts,partial_attempts=0);A=out['arms']['A'];B=out['arms']['B'];out['paired_differences']={k:A[k]-B[k] for k in ('loop_wall','full_arm_wall')};out['actual_adjacency']=B['boundary_counts']['reused'];return out
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1])),indent=2))
