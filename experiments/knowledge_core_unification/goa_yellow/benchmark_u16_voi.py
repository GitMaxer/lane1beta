"""Actual authored U16 reveal feasibility, no learned labels or write authority."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
from collections import Counter,defaultdict
from itertools import combinations
from dataclasses import replace
from time import perf_counter_ns
from experiments.knowledge_core_unification.goa_yellow.benchmark_upstream_u16_transfer import load_reference,collect_audit,CB,OWNER,PIN
from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
from experiments.knowledge_core_unification.goa_yellow.law_catalog import caller_catalog_pin
from experiments.knowledge_core_unification.goa_yellow.proofs import Query
from experiments.knowledge_core_unification.goa_yellow.logical_orchestration import LogicalTask,FlatCertificate
from experiments.knowledge_core_unification.goa_yellow.samecall_logical_reuse import orchestrate_reused
CAP=2048;PROVIDER_FEE=16;GRANT=CAP+PROVIDER_FEE+1
PANELS=((1000,1701),(1000,1717),(5000,1741))
def literal(w,laws,scope,q):
 conflict=False
 def slot(s,p):
  nonlocal conflict
  vals={r.obj for r in w.lookup(scope,s,p)}
  if w.schema[p].functional and len(vals)>1:conflict=True;return set()
  return vals
 direct=slot(q.subject,q.predicate);derived=set()
 if not conflict:
  for law in laws:
   w.check(law,q.subject);assert all(w.scope_versions.get(k)==v for k,v in law.fit_versions)
   if law.guard and law.guard[1] not in slot(q.subject,law.guard[0]):continue
   f={q.subject}
   for p in law.path:f={v for a in f for v in slot(a,p)}
   derived.update(f)
 both=direct|derived
 if conflict or w.schema[q.predicate].functional and len(both)>1:return 'conflict',()
 return ('unknown' if not both else 'fact' if not derived-direct else 'conditional_derived',tuple((v,'observed' if v in direct else 'conditional') for v in sorted(both)))
def read(b,w,laws,scope,q,cap=CAP):
 p,pc=caller_catalog_pin(b,w,laws,owner=OWNER,context=scope,budget=replace(CB,max_work_units=min(cap,CB.max_work_units)))
 r=orchestrate_reused(b,w,LogicalTask(p,laws,q),budget=cap-pc);assert r.work+pc<=cap
 assert r.primary_qualified and (r.status,r.values)==literal(w,laws,scope,q)
 assert isinstance(r.primary,FlatCertificate) and r.primary.verification.ok and r.primary.verification.independently_closed and r.primary.independent_set_checked
 assert not r.write_permitted and not r.execution_permitted
 return r,p,pc+r.work
def question_menu(w,scope,r):
 fee=1;qs=[]
 for slot in r.primary.extraction.view.slots:
  fee+=1
  if slot.status!='missing':continue
  fee+=4;assert r.primary.extraction.complete and not slot.edge_ids and w.lookup(scope,slot.subject,slot.predicate)==()
  role=w.schema[slot.predicate];assert w.entities[slot.subject]==role.domain
  qs.append((slot.subject,slot.predicate,role.target))
 return tuple(qs),fee
def reveal(provider,w,scope,key):
 # Fixture external provider receives typed exact current empty slot only.
 # Never replace existing row or derive observation from law.
 sub,p,typ=key;assert w.lookup(scope,sub,p)==()
 rows=provider.lookup(scope,sub,p)
 assert len(rows)<=1
 if not rows:return None,PROVIDER_FEE,0
 row=rows[0];assert row.key not in w.records and row.scope==scope and row.subject==sub and row.role==p and w.entities[row.obj]==typ
 before=w.version;t=perf_counter_ns();nw=w.revise(add=(row,));dt=perf_counter_ns()-t
 assert w.version==before and nw.version!=before and nw.scope_versions[scope]!=w.scope_versions[scope]
 assert nw.lookup(scope,sub,p)==(row,)
 return nw,PROVIDER_FEE+len(rows),dt
def eval_panel(core,bench,worlds,b,size,seed):
 split=worlds.generate(size,seed);laws=tuple(x.law for x in bench.learn(split,seed));assert all(laws)
 cases=[]
 for scope in list(split.vocab)[2:]:
  for sub in split.vocab[scope]:cases.append(('benchmark:held',split.visible,laws,scope,sub,256,core.read(split.visible,laws,scope,sub)))
 ac,checks=collect_audit(core,bench,split,laws);cases+=ac;assert checks['restored_snapshot']
 rows=[];provider=None;hidden_eval=[]
 for i,(tag,w,ll,scope,sub,ob,oa) in enumerate(cases):
  q=Query(sub,ll[0].head);before=w.version;r,p,cost=read(b,w,ll,scope,q);qs,fee=question_menu(w,scope,r);assert cost+fee<=CAP
  rec=dict(i=i,case=tag,scope=scope,before_status=r.status,before_observed=sum(s=='observed' for v,s in r.values),before_conditional=sum(s=='conditional' for v,s in r.values),upstream_before=oa.status,query_cost=cost,menu_fee=fee,actions=[])
  after_values=None
  for key in qs:
   if provider is None:provider=split.visible.revise(add=split.hidden) # external fixture producer only
   nw,acost,wall=reveal(provider,w,scope,key);act=dict(role=key[1],provider_cost=acost,simulation_wall_ns=wall,available=nw is not None,verified=False,observed_gain=0)
   if nw is not None:
    assert all(nw.scope_versions[k]==v for l in ll for k,v in l.fit_versions)
    z,np,post=read(b,nw,ll,scope,q)
    assert np.generation!=p.generation and p.generation==before and np.scope_version!=p.scope_version
    assert z.primary.verification.ok
    a_after=core.read(nw,ll,scope,sub)
    act.update(verified=True,post_cost=post,total_action_work=acost+post,after_status=z.status,after_observed=sum(s=='observed' for _,s in z.values),after_conditional=sum(s=='conditional' for _,s in z.values),observed_gain=sum(s=='observed' for _,s in z.values)-rec['before_observed'],same_endpoints=tuple(v for v,_ in r.values)==tuple(v for v,_ in z.values),upstream_after=a_after.status,independent_support_gain=int(a_after.status=='supported')-int(oa.status=='supported'))
    assert act['total_action_work']<=GRANT
    after_values=tuple(v for v,_ in z.values)
   else:act.update(total_action_work=acost)
   rec['actions'].append(act)
  assert w.version==before
  rows.append(rec)
  if tag=='benchmark:held':hidden_eval.append((sub,tuple(v for v,_ in r.values),after_values))
 # Hidden labels opened after all queries & action menu, independently evaluated.
 truth={f.subject:f.obj for f in split.hidden}
 hidden=dict(n=len(hidden_eval),before_exact=sum(x==(truth[s],) for s,x,y in hidden_eval),after_exact=sum(y==(truth[s],) for s,x,y in hidden_eval))
 return rows,hidden
def batches(rows,seed):
 # Explicit independent per-query snapshots: interleave observed offered roles
 # before external outcomes are inspected. No use action availability/reward.
 role_lists=defaultdict(list)
 for r in rows:
  if len(r['actions'])==1:role_lists[r['actions'][0]['role']].append(r)
 ordered=[]
 while any(role_lists.values()):
  for role in sorted(role_lists):
   if role_lists[role]:ordered.append(role_lists[role].pop(0))
 episodes=[ordered[i:i+4] for i in range(0,len(ordered),4)]
 out={}
 for count in (1,2):
  totals=defaultdict(Counter)
  for n,ep in enumerate(episodes):
   k=min(count,len(ep));ids=range(len(ep));common=sum(r['query_cost']+r['menu_fee'] for r in ep)+len(ep);cap=common+k*GRANT
   rng=random.Random(seed+n*191+count);u=list(ids);rng.shuffle(u)
   selected={
    'uncertainty':sorted(ids,key=lambda i:(-ep[i]['before_conditional'],i))[:k],
    'cheapest':sorted(ids,key=lambda i:(ep[i]['query_cost'],i))[:k],
    'typed_reach':sorted(ids,key=lambda i:(ep[i]['actions'][0]['role']!='h',i))[:k],
    'uniform':u[:k],
   }
   def quality(z):return sum(max(0,ep[i]['actions'][0]['observed_gain']) for i in z)
   def spent(z):return common+sum(ep[i]['actions'][0]['total_action_work'] for i in z)
   # Exactly k explicit inspection grants, no stop vs forced-refusal artifact.
   selected['oracle']=min(combinations(ids,k),key=lambda z:(-quality(z),spent(z),z))
   for name,z in selected.items():
    cost=spent(z);assert cost<=cap
    totals[name].update(episodes=1,selected=len(z),quality=quality(z),work=cost,cap=cap)
  out[str(count)]=totals
 return out
def run(ref):
 core,_,bench,worlds,pins=load_reference(ref);b=bind_hkb_read(core.read);parts={}
 for size,seed in PANELS:
  rs,hid=eval_panel(core,bench,worlds,b,size,seed)
  allacts=[a for r in rs for a in r['actions']]
  parts[f'{size}/{seed}']=dict(rows=rs,hidden=hid,menu_hist=dict(Counter(len(r['actions']) for r in rs)),groups={g:dict(Counter((a['role']+':'+str(a['observed_gain'])+':'+str(a.get('independent_support_gain',0))) for r in rs if r['case']==g for a in r['actions'])) for g in sorted({r['case'] for r in rs})},roles=dict(Counter(a['role'] for a in allacts)),available=sum(a['available'] for a in allacts),verified=sum(a['verified'] for a in allacts),simulation_revision_wall_ns=sum(a['simulation_wall_ns'] for a in allacts),batches=batches(rs,seed))
 return dict(source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),protocol_sha256=sha256(Path(__file__).with_name('U16_VOI_PROTOCOL.md').read_bytes()).hexdigest(),author_pin=PIN,source_files=pins,parts=parts)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--reference',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 d=run(a.reference);Path(a.output).write_text(json.dumps(d,sort_keys=True)+'\n');print(json.dumps({**d,'parts':{k:{kk:vv for kk,vv in v.items() if kk!='rows'} for k,v in d['parts'].items()}},indent=2))
