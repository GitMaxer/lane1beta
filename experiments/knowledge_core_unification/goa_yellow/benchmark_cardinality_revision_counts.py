"""Fresh actual HKB external direct revision panel, exact current oracle."""
from collections import Counter
from dataclasses import replace
from itertools import combinations
import json,random
from pathlib import Path
from .cardinality_revision_counts import CardinalityRevisionInput,cardinality_revision_chain
from .benchmark_large_cardinality_admission import fixture
from .test_grouped_fact_masks import load_actual
from .hkb_direct import bind_hkb_read

SEEDS=(881139,881157);SIZES=(128,512,1024,4096);FAMILIES=('functional_pair','source_rich','sparse_unique');FACTORS=(100,300,10000)
REVISION_NAMES=('base','irrelevant_other_scope','irrelevant_current_scope','same_counts_new_id','source_change','object_change','empty_demanded_slot','restore_slot_schema_flip','all_source_labels_dirty')

def sequence(h,Request,Budget,extract,n,f,seed):
 rng=random.Random(seed*17+n)
 if f!='sparse_unique':base,req,_=fixture(h,Request,n,f,seed);roles=base.roles;entities=dict(base.entities);facts=list(base.facts);subjects=req.subjects
 else:
  subjects=('a0','a1','a2','a3');entities={x:'T' for x in subjects};entities.update({f'o{i:05d}':'T' for i in range(max(1,n-4))});entities['empty']='T';entities['outside']='T'
  roles=(h.Role('r','T','T',False),);objects=tuple(x for x in entities if x.startswith('o'));facts=[h.Fact(f'k{i:05d}','C',subjects[i%4] if i<len(objects) else subjects[(i+1)%4],'r',objects[i%len(objects)],f'src{i:05d}') for i in range(n)]
 # Ensure non-demanded current and external scope records exist independently.
 entities['outside']='T';entities['outside2']='T';eb=Budget(max_work_units=10**9,max_edges=n,max_nodes=n+16,max_seeds=8,max_rows=n,max_roles=16,max_role_checks=4096,max_lookups=4096)
 rt=next(r for r in roles if r.domain=='T' and r.target=='T');outside=h.Fact('irrel_global','other','outside',rt.name,'outside2','external');local=h.Fact('irrel_local','C','outside',rt.name,'outside2','external2')
 snapshots=[]
 def emit(name):
  w=h.Map(entities,roles,tuple(facts));q=Request('owner',w.version,'C',tuple(r.name for r in roles),1,subjects=subjects,expected_scope_version=w.scope_versions['C']);view=extract(w,q,eb,owner='owner');assert view.complete
  snapshots.append((name,w,q,view,eb))
 emit('base');facts.append(outside);emit('irrelevant_other_scope');facts.append(local);emit('irrelevant_current_scope')
 # Exact same structural counts, new current observation ID. Choose one
 # active subject row, current canonical witness must use current IDs only.
 idx=next(i for i,x in enumerate(facts) if x.scope=='C' and x.subject in subjects);facts[idx]=replace(facts[idx],key='replacement_identity');emit('same_counts_new_id')
 facts[idx]=replace(facts[idx],source='fresh_local_source');emit('source_change')
 row=facts[idx];role=next(r for r in roles if r.name==row.role);choices=[x for x,t in entities.items() if t==role.target and x!=row.obj];facts[idx]=replace(row,obj=rng.choice(choices));emit('object_change')
 # Remove whole demanded current slot; actual lookup returns empty tuple. Keep
 # explicit request seeds and roles unchanged, outside current scope remains.
 slot=(facts[idx].subject,facts[idx].role);removed=[x for x in facts if x.scope=='C' and (x.subject,x.role)==slot];removed_keys={x.key for x in removed};facts=[x for x in facts if x.key not in removed_keys];emit('empty_demanded_slot')
 facts.extend(replace(x,key='restored_'+x.key) for x in removed);roles=tuple(replace(r,functional=not r.functional) if r.name==slot[1] else r for r in roles);emit('restore_slot_schema_flip')
 facts=[replace(x,source='dirty_'+x.source) if x.scope=='C' and x.subject in subjects else x for x in facts];emit('all_source_labels_dirty')
 assert tuple(x[0] for x in snapshots)==REVISION_NAMES
 assert len(snapshots[0][3].edges)==n and len(snapshots[-1][3].edges)==n
 assert any(s.subject==slot[0] and s.predicate==slot[1] and s.status=='missing' and not s.edge_ids for s in snapshots[6][3].slots)
 return snapshots

def oracle(w,view,classify):
 weights=Counter((x.subject,x.predicate,x.object,x.source) for x in view.edges)
 if not weights:return 0
 if len({x.source for x in view.edges})==len(view.edges):return max(Counter((x.subject,x.predicate,x.object) for x in view.edges).values())
 reps={}
 for x in view.edges:reps.setdefault((x.subject,x.predicate,x.object,x.source),x.id)
 keys=tuple(reps.values());n=len(keys);assert n<=16,(n,keys)
 p=classify(w,scope=view.context,version=w.version,scope_version=view.scope_version,keys=keys,budget=n+n*(n-1)//2);allowed={frozenset(x) for x in p.compatible};weighted={k:weights[prop] for prop,k in reps.items()}
 return max(sum(weighted[k] for k in ks) for i in range(n+1) for ks in combinations(keys,i) if all(frozenset(pair) in allowed for pair in combinations(ks,2)))

def main():
 h,classify,Request,Budget,extract,verify=load_actual();binding=bind_hkb_read(h.read);rows=[]
 for seed in SEEDS:
  for n in SIZES:
   for f in FAMILIES:
    seq=sequence(h,Request,Budget,extract,n,f,seed);truth=[oracle(w,v,classify) for name,w,q,v,eb in seq]
    for factor in FACTORS:
     total=n*factor;steps=tuple(CardinalityRevisionInput(w,q,v,eb,max(0,total-v.cost.work_units)) for name,w,q,v,eb in seq)
     modes=('full_large','count_rebuild','count_delta')+(('full_legacy',) if n<=512 else ())
     for mode in modes:
      result=cardinality_revision_chain(steps,binding=binding,owner='owner',max_local_rows=n,mode=mode)
      for i,(r,(name,w,q,v,eb),exact) in enumerate(zip(result,seq,truth)):
       assert r.work+v.cost.work_units<=total and (r.owner,r.generation,r.scope,r.scope_version)==(q.owner,q.generation,q.context,q.expected_scope_version)
       if r.ok:
        current_ids={x.id for x in v.edges};assert r.cardinality==exact and r.result.independently_optimal and all(k in current_ids for k in r.witness)
       else:assert not r.witness and r.result is None
       if factor==10000:assert r.ok,(seed,n,f,mode,name,r.reason)
       rows.append(dict(seed=seed,n=n,family=f,factor=factor,mode=mode,step=i,revision=name,current_rows=len(v.edges),cert=r.ok,truth=exact,count=r.cardinality,work=r.work+v.cost.work_units,extraction=v.cost.work_units,request=r.request_work,verify=r.verification_work,prep=r.preparation_work,solve=r.solver_work,audit=r.audit_work,reason=r.reason,previous_certified=r.previous_certified,unchanged_groups=r.unchanged_groups,changed_groups=r.changed_groups,winner_reused=r.winner_reused))
    print(seed,n,f,truth,flush=True)
 Path(__file__).with_name('CARDINALITY_REVISION_BENCHMARK.json').write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
