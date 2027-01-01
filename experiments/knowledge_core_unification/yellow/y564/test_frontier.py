"""Independent exhaustive small geometry and WHOLE-facet partition oracle."""
import itertools,random,unittest,copy
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y564.frontier import *

def field(sizes,values=None):
 h=np.zeros((64,4),dtype='f8')
 for i,s in enumerate(sizes):h[i,:s]=[1.]*s if values is None else values[i]
 return h

def partitions(ids,sizes,capacity):
 # Independent recursive insertion into existing/new bin, each partition once.
 def f(todo,bins):
  if not todo:
   yield tuple(tuple(x) for x in bins);return
  i=todo[0];rest=todo[1:]
  for j,b in enumerate(bins):
   if sum(sizes[k] for k in b)+sizes[i]<=capacity:
    q=[list(t) for t in bins];q[j].append(i);yield from f(rest,q)
  if sizes[i]<=capacity:yield from f(rest,[*bins,[i]])
 yield from f(list(ids),[])

def oracle(h,seen,gains,safe,scale,active_cap,cells=128):
 pending=(h>0)&~seen;a=tuple(map(int,np.flatnonzero(pending.any(1))));sz={i:int(pending[i].sum()) for i in a};N=len(gains);caps=[len(g) for g in gains];opts=[tuple(z for z in range(N) if safe[z] and caps[z]>=max(3,sz[i])) for i in a];out=[]
 for assignment in itertools.product(*opts):
  if any(assignment.count(z)>cells//4 for z in range(N)):continue
  pp=[tuple(partitions([i for i,zz in zip(a,assignment) if zz==z],sz,caps[z])) for z in range(N)]
  for zonebins in itertools.product(*pp):
   ks=tuple(len(b) for b in zonebins);lower=max(max(ks),(sum(ks)+active_cap-1)//active_cap);units=0;ok=True
   for z,bins in enumerate(zonebins):
    g=sorted(gains[z],reverse=True)
    for b in bins:
     vals=[float(h[i,j]) for i in sorted(b) for j in range(4) if pending[i,j]]
     for v,k in zip(vals,g):
      x=float(scale)*v/float(k);r=x*Q
      if not np.isfinite(r) or x<=0:ok=False;break
      u=max(1,round(r))
      if u>UNIT_MAX:ok=False;break
      units+=u
   if ok:
    ratio=max((F(sum(sz[i] for i,zz in zip(a,assignment) if zz==z),caps[z]) for z in range(N) if z in assignment),default=F(0));out.append(((lower,sum(ks),units),(ratio,assignment,zonebins)))
 triples=sorted(set(x[0] for x in out));front=[v for v in triples if not any(all(a<=b for a,b in zip(w,v)) and any(a<b for a,b in zip(w,v)) for w in triples)]
 # Bin order in insertion enumerator is canonical by minimum original facet.
 return {v:min(pref for ob,pref in out if ob==v) for v in front}
class Tests(unittest.TestCase):
 def test_unequal_gain_alternate(self):
  h=field([4]);seen=np.zeros_like(h,bool);g=((.1,)*4,(10.,)*4);r=search(h,seen,g,(True,True),.1,F(1,10),10)
  self.assertEqual(r['status'],'alternate_detached_feasible');self.assertEqual(r['baseline']['assignment'],[0]);self.assertEqual(r['selected']['assignment'],[1]);self.assertTrue(r['frontier_complete']);self.assertFalse(r['physical_authority'])
 def test_more_events_lower_mass_no_split(self):
  h=field([3,3]);seen=np.zeros_like(h,bool);g=((10.,10.,10.,10.,.1,.1,.1),())
  r=search(h,seen,g,(True,False),.1,F(1,10),10)
  self.assertEqual(r['baseline']['demand'],[1,0]);self.assertEqual(r['selected']['demand'],[2,0]);self.assertEqual(r['selected']['bins'],[[[0],[1]],[]]);self.assertEqual(r['selected']['lower_ticks'],2);self.assertEqual(r['status'],'alternate_detached_feasible');self.assertEqual(len(r['frontier']),2)
  time=search(h,seen,g,(True,False),.1,F(1,10),1);self.assertEqual(time['status'],'proved_no_feasible_geometry')
 def test_baseline_support_preserved_even_if_much_cheaper(self):
  h=field([4,3]);v=field([4,3],[[.1,.2,.3,.4],[.5,.6,.7]]);g=((.5,)*7,(2.,)*7);s=np.zeros_like(h,bool)
  a=search(h,s,g,(True,True),.01,F(100),64);b=search(v,s,g,(True,True),.01,F(100),64)
  for r in (a,b):self.assertEqual(r['status'],'baseline_feasible');self.assertEqual(r['baseline'],r['selected'])
  self.assertEqual(a['selected']['assignment'],b['selected']['assignment']);self.assertEqual(a['selected']['bins'],b['selected']['bins']);self.assertNotEqual(a['selected']['mass_units'],b['selected']['mass_units'])
 def test_bound_not_infeasibility(self):
  h=field([4,3,2]);s=np.zeros_like(h,bool);g=((.1,)*7,(10.,)*7)
  a=search(h,s,g,(True,True),.1,F(100),64,work_cap=1);self.assertEqual(a['status'],'baseline_feasible');self.assertFalse(a['frontier_complete']);self.assertEqual(a['frontier'],[])
  b=search(h,s,g,(True,True),.1,F(1,1000),64,work_cap=1);self.assertEqual(b['status'],'bounded_search_refusal');self.assertFalse(b['frontier_complete'])
 def test_partial_custody_and_range(self):
  h=field([3]);s=np.zeros_like(h,bool);s[0,0]=True
  with self.assertRaises(ValueError):search(h,s,((1.,)*3,(1.,)*3),(True,True),.1,F(1),5)
  s[:]=False;r=search(h,s,((.001,)*3,(.001,)*3),(True,True),1e9,F(10**15),5);self.assertEqual(r['status'],'proved_no_feasible_geometry');self.assertTrue(r['frontier_complete'])
 def test_complete(self):
  h=field([2]);s=h>0;r=search(h,s,((1.,)*3,(1.,)*3),(True,True),.1,F(1),5);self.assertEqual(r['status'],'complete_no_residual')
 def test_independent_exhaustive(self):
  rng=random.Random(564)
  for case in range(36):
   n=rng.choice([2,3,4]);sizes=[rng.randrange(1,5) for _ in range(rng.randrange(1,6))];h=field(sizes,[[rng.choice([.03125,.125,.5,1.]) for _ in range(s)] for s in sizes]);s=np.zeros_like(h,bool)
   if len(sizes)>2 and case%4==0:s[0]=h[0]>0
   gs=tuple(tuple(rng.choice([.125,.5,1.,2.,4.]) for _ in range(rng.randrange(3,8))) for z in range(n));safe=tuple(rng.random()>.2 for _ in range(n));scale=rng.choice([.01,.125,.5]);ac=rng.randrange(1,n+1)
   r=search(h,s,gs,safe,scale,F(rng.randrange(0,8),8),rng.randrange(1,8),active_cap=ac)
   self.assertTrue(r['frontier_complete']);expected=oracle(h,s,gs,safe,scale,ac)
   actual={objective(c):preference(c) for c in r['frontier']};self.assertEqual(actual,expected,case)
 def test_q22_ties_minimum_and_max(self):
  self.assertEqual(represented_units([.5/Q,1.5/Q,2.5/Q],[1.,1.,1.],1.),(1,2,2))
  self.assertEqual(represented_units([4.],[1.],1.),(2**24,))
  self.assertIsNone(represented_units([4.+1/Q],[1.],1.))
 def test_alternate_structural_plan_not_existing_epoch_permission(self):
  from experiments.knowledge_core_unification.yellow.y562.test_epoch import fixture
  from experiments.knowledge_core_unification.yellow.y562.epoch import begin,remaining
  from experiments.knowledge_core_unification.yellow.y562.residual_plan import build_residual
  from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
  from experiments.knowledge_core_unification.yellow.y557.plan import verify
  q,m,tt=fixture(56403);orig=q.packet.payload
  # Synthetic tree coefficients only; no native owner is initialized.
  for t,g in zip(tt,(.10,.5,1.5,2.0)):t.w_syn.mul_(g)
  gs=tuple(tuple(v[2] for v in valid(t)) for t in tt);h=q.packet.h();seen=np.zeros(h.shape,bool);scale=.01
  r=search(h,seen,gs,(True,)*4,scale,F(100),64);base=r['baseline']['mass_units'];cheap=min(x['mass_units'] for x in r['frontier']);self.assertLess(cheap,base)
  l=begin(q,m,100,pair(F(base-1,Q)),scale);old=remaining(q,m,l,tuple(map(len,gs)),(True,)*4)
  with self.assertRaises(ValueError):build_residual(q,m,l,old['geometry'],tt)
  w=solve_current(q,m,l,tt,(True,)*4);self.assertEqual(w['result']['status'],'alternate_detached_feasible')
  d=detached_plan(q,m,l,tt,(True,)*4,w);self.assertTrue(verify(d['plan']));self.assertLessEqual(unpair(d['plan'].nominal),unpair(l.budget));self.assertFalse(d['existing_y562_append_permission']);self.assertNotEqual(d['plan'].g_sha,old['geometry'].identity);self.assertEqual(q.validate(m).payload,orig)
 def test_immutable_source_wrapper_and_structural_baseline(self):
  from experiments.knowledge_core_unification.yellow.y562.test_epoch import fixture
  from experiments.knowledge_core_unification.yellow.y562.epoch import begin
  from experiments.knowledge_core_unification.yellow.y562.residual_plan import build_residual
  q,m,tt=fixture(56401);orig=q.packet.payload;g=choose(q.packet.h()>0,(7,)*4,(True,)*4,active_cap=2)
  from experiments.knowledge_core_unification.yellow.y557.plan import build
  cs,p=build(q,m,g,tt);l=begin(q,m,100,p.budget,p.scale);w=solve_current(q,m,l,tt,(True,)*4)
  self.assertEqual(w['result']['status'],'baseline_feasible');d=detached_plan(q,m,l,tt,(True,)*4,w);cc,pp=build_residual(q,m,l,g,tt)
  self.assertEqual(d['plan'],pp);self.assertEqual(d['codecs'],cc);self.assertFalse(d['physical_authority']);self.assertEqual(q.validate(m).payload,orig)
  bad=copy.deepcopy(w);bad['result']['selected']['mass_units']+=1
  with self.assertRaises(ValueError):detached_plan(q,m,l,tt,(True,)*4,bad)

if __name__=='__main__':unittest.main()
