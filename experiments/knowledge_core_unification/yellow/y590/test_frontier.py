"""Independent exhaustive current same-facts geometry oracle, detached."""
import itertools,random,unittest,copy
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import digest,pack,unpack,deliver,unpair
from experiments.knowledge_core_unification.yellow.y564.frontier import Q,preference
from .frontier import search,canonical_sig,sig_coords,sig_assignment,obj
from .plan import detached_plan,append_current_from_original

def field(sizes,values=None):
 h=np.zeros((64,4),dtype='f8')
 for i,s in enumerate(sizes):h[i,:s]=[1.]*s if values is None else values[i]
 return h
def entries(gs):
 return tuple(tuple(sorted(((i,i,float(g)) for i,g in enumerate(x)),key=lambda r:(-r[2],r[0]))) for x in gs)
def independent_units(vals,g,scale):
 out=[]
 for v,k in zip(vals,g):
  x=scale*float(v)/float(k);u=max(1,round(x*Q))
  if not np.isfinite(x) or x<=0 or u>2**24:return None
  out.append(u)
 return out
def ind_sig(h,pending,groups,es,scale):
 out=[]
 for z,b in enumerate(groups):
  if not b:continue
  coords=[(i,j) for i in sorted(b) for j in range(4) if pending[i,j]]
  if len(coords)>len(es[z]):return None
  u=independent_units([h[i,j] for i,j in coords],[g for _,_,g in es[z]],scale)
  if u is None:return None
  out.append((z,tuple(sorted((i,j,br,e,k) for (i,j),(br,e,g),k in zip(coords,es[z],u)))))
 return tuple(out)
def partitions(ids,sizes,capacity):
 def f(todo,bins):
  if not todo:yield tuple(tuple(x) for x in bins);return
  i=todo[0];rest=todo[1:]
  for j,b in enumerate(bins):
   if sum(sizes[k] for k in b)+sizes[i]<=capacity:
    q=[list(t) for t in bins];q[j].append(i);yield from f(rest,q)
  if sizes[i]<=capacity:yield from f(rest,[*bins,[i]])
 yield from f(list(ids),[])
def oracle(h,seen,es,safe,route,scale,budget,ticks,req):
 pending=(h>0)&~seen;a=tuple(map(int,np.flatnonzero(pending.any(1))));sz={i:int(pending[i].sum()) for i in a};caps=[len(x) for x in es]
 opts=[tuple(z for z in range(4) if safe[z] and caps[z]>=max(3,sz[i]) and (i not in req or z in route)) for i in a];out={}
 for assignment in itertools.product(*opts):
  if any(assignment.count(z)>32 for z in range(4)):continue
  owner=dict(zip(a,assignment));cur=tuple(tuple(i for i in req if owner[i]==z) for z in range(4));sig=ind_sig(h,pending,cur,es,scale)
  if sig is None:continue
  choices=[tuple(partitions([i for i in a if owner[i]==z and i not in req],sz,caps[z])) for z in range(4)]
  for future in itertools.product(*choices):
   bins=tuple(((cur[z],) if cur[z] else ())+future[z] for z in range(4));ks=tuple(len(x) for x in future);ob0=(1+max(max(ks),(sum(ks)+1)//2),sum(map(len,bins)));mass=0;ok=True
   for z,row in enumerate(bins):
    for ids in row:
     vals=[h[i,j] for i in ids for j in range(4) if pending[i,j]];u=independent_units(vals,[g for b,e,g in es[z]],scale)
     if u is None:ok=False;break
     mass+=sum(u)
   if ok:
    load=[sum(sz[i] for i in a if owner[i]==z) for z in range(4)];ratio=max((F(v,caps[z]) for z,v in enumerate(load) if v),default=F(0));pref=(ratio,assignment,bins);out.setdefault(sig,[]).append(((*ob0,mass),pref))
 final={}
 for sig,values in out.items():
  triples=sorted(set(x[0] for x in values));front=[v for v in triples if not any(all(a<=b for a,b in zip(w,v)) and any(a<b for a,b in zip(w,v)) for w in triples)]
  f={v:min(pref for ob,pref in values if ob==v) for v in front};feasible={v:p for v,p in f.items() if v[0]<=ticks and F(v[2],Q)<=budget};final[sig]=(f,feasible)
 return final
def baseline(h,seen,es,req,scale=.125,route=(0,1)):
 pending=(h>0)&~seen
 for a in itertools.product(route,repeat=len(req)):
  cur=tuple(tuple(i for i,z0 in zip(req,a) if z0==z) for z in range(4));s=ind_sig(h,pending,cur,es,scale)
  if s is not None:return s
 raise AssertionError('test reference infeasible')
class Tests(unittest.TestCase):
 def test_same_original_facets_not_equal_count(self):
  h=field([2,2]);s=np.zeros_like(h,bool);e=entries(((1.,)*4,(2.,)*4,(1.,)*4,(1.,)*4));req=(0,);ref=baseline(h,s,e,req);r=search(h,s,e,(True,)*4,(0,1),.125,F(10),64,req,ref,explicit=True)
  self.assertTrue(r['complete']);self.assertGreater(r['same_batch_zone_changed_signatures'],0)
  for q in r['region']:
   self.assertEqual(sig_coords(q['current_signature']),{(0,0),(0,1)});self.assertNotIn((1,0),sig_coords(q['current_signature']))
  self.assertIsNone(r['selected']);self.assertFalse(r['existing_y585_append_permission'])
 def test_explicit_scope_and_unsafe_reference(self):
  h=field([2]);s=np.zeros_like(h,bool);e=entries(((1.,)*4,)*4);ref=baseline(h,s,e,(0,))
  with self.assertRaises(ValueError):search(h,s,e,(True,)*4,(0,1),.125,F(10),64,(0,),ref)
  with self.assertRaises(ValueError):search(h,s,e,(False,True,True,True),(0,1),.125,F(10),64,(0,),ref,explicit=True)
  with self.assertRaises(ValueError):search(h,s,e,(True,)*4,(1,2),.125,F(10),64,(0,),ref,explicit=True)
 def test_bounded_unknown_and_forced_horizon(self):
  h=field([2,3]);s=np.zeros_like(h,bool);e=entries(((1.,)*4,)*4);ref=baseline(h,s,e,(0,))
  a=search(h,s,e,(True,)*4,(0,1),.125,F(10),64,(0,),ref,explicit=True,work_cap=1);self.assertFalse(a['complete']);self.assertIsNone(a['feasible_signatures']);self.assertEqual(a['region'],[])
  b=search(h,s,e,(True,)*4,(0,1),.125,F(10),1,(0,),ref,explicit=True);self.assertTrue(b['complete']);self.assertEqual(b['feasible_signatures'],0)
  c=search(h,s,e,(True,)*4,(0,1),.125,F(1,1000),64,(0,),ref,explicit=True);self.assertTrue(c['complete']);self.assertEqual(c['feasible_signatures'],0)
 def test_partial_seen_reject_and_no_request_seen(self):
  h=field([2,2]);s=np.zeros_like(h,bool);e=entries(((1.,)*4,)*4);ref=baseline(h,s,e,(1,));s[0,0]=True
  with self.assertRaises(ValueError):search(h,s,e,(True,)*4,(0,1),.125,F(10),64,(1,),ref,explicit=True)
  s[0]=h[0]>0;r=search(h,s,e,(True,)*4,(0,1),.125,F(10),64,(1,),ref,explicit=True);self.assertEqual(r['active_pending'],(1,))
 def test_independent_exhaustive_signature_frontiers(self):
  rng=random.Random(590)
  for case in range(40):
   sizes=[rng.randrange(1,5) for _ in range(rng.randrange(1,6))];h=field(sizes,[[rng.choice([.03125,.125,.5,1.]) for _ in range(s)] for s in sizes]);s=np.zeros_like(h,bool)
   if len(sizes)>2 and case%4==0:s[0]=h[0]>0
   pending=tuple(map(int,np.flatnonzero(((h>0)&~s).any(1))));req=pending[:min(len(pending),rng.randrange(1,3))]
   es=entries(tuple(tuple(rng.choice([.125,.5,1.,2.,4.]) for _ in range(rng.randrange(4,8))) for z in range(4)));safe=(True,True,bool(rng.randrange(2)),bool(rng.randrange(2)));scale=rng.choice([.03125,.125,.5]);budget=F(rng.randrange(0,16),8);ticks=rng.randrange(1,7);ref=baseline(h,s,es,req,scale)
   r=search(h,s,es,safe,(0,1),scale,budget,ticks,req,ref,explicit=True);self.assertTrue(r['complete'])
   exp=oracle(h,s,es,safe,(0,1),scale,budget,ticks,req);actual={q['current_signature']:({obj(c):preference(c) for c in q['frontier']},{obj(c):preference(c) for c in q['feasible_frontier']}) for q in r['region']}
   self.assertEqual(actual,exp,case)
 def test_structural_candidate_custody_and_failed_dose(self):
  from experiments.knowledge_core_unification.yellow.y562.test_epoch import fixture,synthetic
  from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,validate
  from experiments.knowledge_core_unification.yellow.y556.map import choose
  from experiments.knowledge_core_unification.yellow.y557.plan import build,start,choices,propose,transition
  q,m,tt=fixture(59003);orig=q.packet.payload;g=choose(q.packet.h()>0,(7,)*4,(True,)*4,active_cap=2);cc,p=build(q,m,g,tt)
  l0=begin(q,m,100,p.budget,p.scale);s=start(p,100);first=choices(p,s,(True,)*4)[0]['subset'];s,r0=synthetic(p,s,first);l=append_epoch(q,m,l0,g,p,[r0]);v0,seen0=validate(q,m,l);self.assertTrue(seen0.any() and not np.array_equal(seen0,q.packet.h()>0))
  ss=choices(p,s,(True,)*4)[0]['subset'];z=ss[0];route=(z,next(k for k in range(4) if k!=z));owner=digest('actual-owner-fixture');root=digest('actual-root-fixture')
  from .frontier import solve_current
  args=(q,m,l,tt,(True,)*4,route,p,s,g.facet_zone,g.facet_offset,cc,ss,owner,root)
  w=solve_current(*args,explicit=True);self.assertTrue(w['result']['complete'])
  ref=w['reference'];alternatives=[c for a in w['result']['region'] for c in a['feasible_frontier'] if sig_assignment(c['current_signature'])!=sig_assignment(ref['reference_signature'])]
  self.assertTrue(alternatives);c=alternatives[0];b=detached_plan(*args,w,c['sha']);pp=b['plan'];self.assertEqual(pp.scale,l.scale);self.assertEqual(unpair(pp.budget),unpair(l.budget)-unpair(l.spent));self.assertFalse(b['existing_y562_append_permission']);self.assertFalse(b['existing_y585_append_permission'])
  def native_fixture(events):
   s2=start(pp,l.next_tick-1);d=propose(pp,s2,(True,)*4,b['subset']);ds=[deliver(v,np.zeros(pp.width[z],'f4')) if z in b['subset'] else None for z,v in enumerate(d['targets'])]
   sp=np.zeros((4,1,128),'f4');src=np.full((1,128),-1,'i8');read=[None]*4
   for z in b['subset']:
    if events:sp[z,0,z]=1;src[0,z]=z;read[z]=(unpack(ds[z]['realized'])[list(pp.electrodes[z])].astype('f8')*np.asarray(pp.gains[z])).tolist()
   ns,rr=transition(pp,s2,d,ds,dict(tick=s2.next_tick,active=list(route),spikes=pack(sp),source=pack(src)),read)
   sc=dict(owner_sha=owner,root_sha=root,tick=l.next_tick,action_sha=d['sha']);return ns,rr,sc
  for events in (True,False):
   ns,rr,sc=native_fixture(events);l2=append_current_from_original(q,m,100,p.budget,p.scale,[(g,p,[r0])],tt,(True,)*4,route,p,s,g.facet_zone,g.facet_offset,cc,ss,owner,root,w,c['sha'],rr,sc);v2,seen2=validate(q,m,l2)
   self.assertEqual(l2.next_tick,l.next_tick+1);self.assertEqual(unpair(l2.spent),unpair(l.spent)+unpair(ns.spent));self.assertEqual(l2.budget,l.budget);self.assertEqual(v2[seen0].tobytes(),v0[seen0].tobytes());self.assertEqual(q.validate(m).payload,orig)
   self.assertEqual(set(zip(*np.nonzero(seen2&~seen0))),sig_coords(canonical_sig(b['signature'])) if events else set())
  ns,rr,sc=native_fixture(True);sc['root_sha']=digest('other')
  with self.assertRaises(ValueError):append_current_from_original(q,m,100,p.budget,p.scale,[(g,p,[r0])],tt,(True,)*4,route,p,s,g.facet_zone,g.facet_offset,cc,ss,owner,root,w,c['sha'],rr,sc)
  bad=copy.deepcopy(w);bad['result']['remaining_units']+=1;bad['sha']=digest({k:v for k,v in bad.items() if k!='sha'})
  with self.assertRaises(ValueError):detached_plan(*args,bad,c['sha'])
if __name__=='__main__':unittest.main()
