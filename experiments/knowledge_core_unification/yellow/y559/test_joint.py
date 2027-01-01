"""Independent exhaustive dyadic small oracle and adversarial tests."""
import copy,itertools,random,unittest
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y559.joint import *

def scope(n=4):return Scope('a'*64,'b'*64,'c'*64,17,n,'synthetic')
def chemistry(sc,unsafe=(),phase='awake',global_ado=.1):
 return dict(tick=sc.tick,phase=phase,atp=[.1 if z in unsafe else .8 for z in range(sc.n_zones)],ado=[.1]*sc.n_zones,global_ado=global_ado)
def obs(sc,z,cost=1,*,chem=None,kind='normal',gaps=None,slopes=None):
 g=np.full(CELLS,-1.,dtype='f8');k=np.ones(CELLS);e=np.zeros(CELLS,bool)
 if kind!='unsupported':
  gg=[GUARD-(cost-.5)/Q] if gaps is None else gaps;e[:len(gg)]=True;g[:len(gg)]=gg
  if slopes is not None:k[:len(gg)]=slopes
 if kind=='stock':g[0]=.01
 return observation(sc,z,g,k,e,e&(g>0),chem or chemistry(sc),digest(['test',z,kind,cost]))
def defaults(n,cap=4,call=8):return [LocalLimits(1,3,cap,call)]*n

def oracle(sc,observations,requested,local,shared):
 # Independent exhaustive enumeration, no use of _minimum or local_assess.
 # For every selected zone enumerate every represented cell action, then
 # cross all local costs jointly under the actual shared integer budget.
 budget=min(shared.per_tick_units,shared.cumulative_units-shared.spent_before_units);opts=[];guard=F(float(GUARD))+F(float(PAD))
 for z in requested:
  r=observations[z];lim=local[z];p=[(False,0)]
  if r is not None:
   ch=r['chem'];safe=ch['phase']=='awake' and ch['global_ado']<=.75
   ids=range(sc.n_zones) if shared.chemistry_mode=='all_zones' else [z]
   safe=safe and all(ch['atp'][j]>=.25 and ch['ado'][j]<=.75 for j in ids)
   if safe:
    g=unpack(r['gap']);k=unpack(r['slope']);e=unpack(r['eligible']);s=unpack(r['stock']);ii=np.flatnonzero(e)
    if s.any():p.append((True,0))
    else:
     possible=set()
     for ns in itertools.product(range(lim.cell_extra_units+1),repeat=len(ii)):
      if sum(ns)>lim.call_extra_units:continue
      margins=[F(float(g[i]))+F(float(k[i]))*F(n,Q) for i,n in zip(ii,ns)]
      if any(-guard<v<=guard for v in margins):continue
      count=sum(v>guard for v in margins)
      if lim.min_spikes<=count<=lim.max_spikes:possible.add(sum(ns))
     p.extend((True,n) for n in sorted(possible))
  opts.append(p)
 allcost={}
 for actions in itertools.product(*opts):
  ss=tuple(z for z,(selected,n) in zip(requested,actions) if selected);cost=sum(n for selected,n in actions)
  if cost<=budget:allcost[ss]=min(allcost.get(ss,cost),cost)
 best=min(allcost,key=lambda ss:(-len(ss),allcost[ss],ss));front=[]
 for k in range(len(requested)+1):
  a={ss:v for ss,v in allcost.items() if len(ss)==k}
  if a:
   m=min(a.values());front.append(dict(cardinality=k,min_units=m,equal_cost_subsets=[list(ss) for ss in sorted(a) if a[ss]==m]))
 return list(best),allcost[best],front

class Tests(unittest.TestCase):
 def test_binding_global_count(self):
  sc=scope(3);o=[obs(sc,z,c) for z,c in enumerate([3,2,2])];r=allocate(sc,o,(0,1,2),defaults(3),SharedLimits(4,8,2))
  self.assertEqual((r['selected'],r['selected_units']),([1,2],4));self.assertEqual(greedy(r,[0,1,2]),dict(subset=[0],units=3));self.assertFalse(r['physical_authority']);self.assertTrue(verify(r,sc,o,(0,1,2),defaults(3),SharedLimits(4,8,2)))
 def test_budget_cost_tie_and_frontier(self):
  sc=scope(4);o=[obs(sc,z,c) for z,c in enumerate([3,1,1,1])];r=allocate(sc,o,(0,1,2,3),defaults(4),SharedLimits(2,8,6))
  self.assertEqual(r['selected'],[1,2]);self.assertEqual(r['cardinality_frontier'][-1]['equal_cost_subsets'],[[1,2],[1,3],[2,3]])
  self.assertEqual(r['spent_after_if_committed'],8)
 def test_unknown_unsafe_zero_stock(self):
  sc=scope();c=chemistry(sc,unsafe=(2,));o=[None,obs(sc,1,kind='stock',chem=c),obs(sc,2,kind='stock',chem=c),obs(sc,3,kind='unsupported',chem=c)];r=allocate(sc,o,(0,1,2,3),defaults(4),SharedLimits(0,8,8))
  self.assertEqual(r['selected'],[1]);self.assertEqual(r['local'][0]['status'],'unobserved');self.assertEqual(r['local'][2]['reason'],'chemical_refusal');self.assertEqual(r['local'][3]['reason'],'insufficient_reachable_eligible')
  a=allocate(sc,o,(0,1,2,3),defaults(4),SharedLimits(0,8,8,'all_zones'));self.assertEqual(a['selected'],[])
 def test_missing_peer_no_cross_action(self):
  sc=scope(3);sc2=Scope(sc.owner_sha,sc.root_sha,'d'*64,sc.tick,3,'synthetic');o=[obs(sc,0),obs(sc2,1),None]
  with self.assertRaises(ValueError):allocate(sc,o,(0,1,2),defaults(3),SharedLimits())
 def test_stale_clock(self):
  sc=scope(3);o=[obs(sc,0),None,None];o[0]['chem']['tick']=16;o[0]['sha']=digest({k:v for k,v in o[0].items() if k!='sha'})
  with self.assertRaises(ValueError):allocate(sc,o,(0,),defaults(3),SharedLimits())
 def test_mandatory(self):
  sc=scope(3);o=[obs(sc,0,gaps=[-.0001,-.0001]),obs(sc,1,gaps=[-.0001],slopes=[.01]),obs(sc,2,gaps=[-.01])]
  ll=[LocalLimits(1,1,3,5),LocalLimits(1,3,3,5),LocalLimits(1,3,3,5)];r=allocate(sc,o,(0,1,2),ll,SharedLimits(5,8,0))
  self.assertEqual([x['reason'] for x in r['local']],['too_many_near_threshold_cells','mandatory_unreachable','minimum_exact']);self.assertEqual(r['selected'],[2])
 def test_existing_stock_preserved(self):
  sc=scope(3);g=[.01]*4;o=[obs(sc,0,gaps=g),None,None];r=allocate(sc,o,(0,),defaults(3),SharedLimits(0,8,8));self.assertEqual(r['selected'],[0]);self.assertEqual(r['local'][0]['stock_count'],4);self.assertEqual(r['selected_units'],0)
 def test_exact_signed_zero(self):
  sc=scope(3);o=[obs(sc,0,gaps=[-0.0],slopes=[1.]),None,None];r=allocate(sc,o,(0,),defaults(3),SharedLimits(3,8,0));self.assertEqual(r['selected'],[0]);self.assertTrue(np.signbit(unpack(o[0]['gap'])[0]));self.assertTrue(r['local'][0]['guarded'])
 def test_tamper(self):
  sc=scope(3);o=[obs(sc,z) for z in range(3)];ll=defaults(3);b=SharedLimits(2,8,0);r=allocate(sc,o,(0,1,2),ll,b);r['selected']=[2];r['sha']=digest({k:v for k,v in r.items() if k!='sha'})
  with self.assertRaises(ValueError):verify(r,sc,o,(0,1,2),ll,b)
 def test_full_active_cost_grid(self):
  panels=0
  for n in (3,4):
   sc=scope(n);ll=defaults(n,cap=3,call=3)
   for costs in itertools.product((1,2,3),repeat=n):
    o=[obs(sc,z,v) for z,v in enumerate(costs)]
    for budget in range(7):
     b=SharedLimits(budget,6,0)
     r=allocate(sc,o,tuple(range(n)),ll,b)
     self.assertEqual((r['selected'],r['selected_units'],r['cardinality_frontier']),oracle(sc,o,tuple(range(n)),ll,b),(n,costs,budget));panels+=1
  self.assertEqual(panels,756)
 def test_small_exhaustive(self):
  rng=random.Random(559);panels=0
  for n in (3,4):
   for j in range(30):
    sc=scope(n);ch=chemistry(sc,unsafe=tuple(z for z in range(n) if rng.random()<.12),global_ado=.8 if j==0 else .1);o=[];ll=[]
    for z in range(n):
     k=rng.choice([1,2]);g=[rng.choice([-.0001,-.0017,-.0056,-.0095,-.02,.01]) for _ in range(k)];s=[rng.choice([.5,1.,2.]) for _ in range(k)]
     o.append(None if rng.random()<.1 else obs(sc,z,gaps=g,slopes=s,chem=ch));ll.append(LocalLimits(rng.choice([1,2]),2,rng.randint(0,3),rng.randint(0,6)))
    req=tuple(z for z in range(n) if rng.random()>.1);b=SharedLimits(rng.randint(0,8),8,rng.randint(0,8),rng.choice(['local','all_zones']))
    r=allocate(sc,o,req,ll,b);expected=oracle(sc,o,req,ll,b)
    self.assertEqual((r['selected'],r['selected_units'],r['cardinality_frontier']),expected,(n,j));panels+=1
  self.assertEqual(panels,60)

if __name__=='__main__':unittest.main()
