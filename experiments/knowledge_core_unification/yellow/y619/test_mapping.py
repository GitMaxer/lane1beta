import itertools,random,unittest,copy
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import digest,pack
from experiments.knowledge_core_unification.yellow.y473.test_sparse_codec import tree
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from .mapping import exact_best,typed_map,positive_entries,cross_interval,solve,Q
class Tests(unittest.TestCase):
 def test_exact_bitset_independent_exhaustive(self):
  rng=random.Random(619)
  for _ in range(120):
   opts=[{u:(F(rng.randrange(1,20),10),i,F(1)) for u in set(rng.randrange(1,9) for _ in range(rng.randrange(1,6)))} for i in range(rng.randrange(1,5))];cap=rng.randrange(1,30);allv=[]
   for us in itertools.product(*[list(x) for x in opts]):
    if sum(us)<=cap:allv.append((sum(us),tuple((opts[i][u][0],u,opts[i][u][1]) for i,u in enumerate(us)),us))
   best,w,unk,lb=exact_best(opts,cap)
   self.assertFalse(unk)
   if not allv:self.assertIsNone(best);continue
   exp=min(allv,key=lambda x:(-x[0],x[1]));self.assertEqual(best['total'],exp[0]);self.assertEqual(tuple(z[1] for z in best['assignment']),exp[2]);self.assertEqual(lb,sum(min(z) for z in opts))
 def test_cross_afferent_literal_interval(self):
  old=100000;g=F(1);weak=F(1,2);fact=F(old,Q);lo,hi=cross_interval(old,g,weak,fact,F(1,50000),F(1,100000),1000000);self.assertLess(lo,2*old);self.assertGreater(hi,2*old);self.assertGreater(lo,old);lo2,hi2=cross_interval(old,g,weak,fact,F(1,50000),F(1,100000),old);self.assertGreater(lo2,hi2)
 def test_explicit_typed_map_tree_membership_and_scope(self):
  t=tree(set());a=np.zeros(t.d,'f4');q=a.copy();channels=[];assignment=[];take=valid(t)[:4];branches=[]
  for i,(b,e,g) in enumerate(take):
   u=50000+i;q[e]=np.float32(u)/np.float32(Q);channels.append(dict(fact=[8,i],branch=b,electrode=e,gain=g,value=float(F(u,Q)*F(float(g))),old_units=u));assignment.append((i,u,e,F(float(g))));branches.append(b)
  pins={k:digest('synthetic '+k) for k in ('owner_sha','root_sha','source_pin','h_sha','old_plan_sha','original_stock_probe_sha','original_ledger_seal')};pins.update(actual_base_sha=pack(a)['sha'],old_target_sha=pack(q)['sha'],tick=21,zone=0,actual_current_route=[0,1],current_safe=[True]*4);u=sum(x['old_units'] for x in channels);out=typed_map(t,a,q,pins,channels,tuple(branches),assignment,F(1),F(1,50000),F(1,10000),u,u,'same_physical_branch');self.assertEqual(out['new_current_units'],u);self.assertFalse(out['existing_SparseCodec_authority']);self.assertFalse(out['physical_authority']);
  bad=copy.deepcopy(assignment);bad[0]=(0,assignment[0][1],assignment[1][2],assignment[0][3])
  with self.assertRaises(ValueError):typed_map(t,a,q,pins,channels,tuple(branches),bad,F(1),F(1,50000),F(1,10000),u,u,'same_physical_branch')
  wrong=dict(pins,actual_base_sha=digest('other'))
  with self.assertRaises(ValueError):typed_map(t,a,q,wrong,channels,tuple(branches),assignment,F(1),F(1,50000),F(1,10000),u,u,'same_physical_branch')
  badbr=tuple([branches[1],branches[0],*branches[2:]])
  with self.assertRaises(ValueError):typed_map(t,a,q,pins,channels,badbr,assignment,F(1),F(1,50000),F(1,10000),u,u,'same_physical_branch')
 def test_bounded_unknown_not_approximate(self):
  x={1:(F(0),0,F(1)),2:(F(1),0,F(1))};r,w,unk,lb=exact_best([x,x],3,1);self.assertTrue(unk);self.assertIsNone(r)
 def test_physical_branch_positivity(self):
  t=tree(set());out=positive_entries(t);mask=t.mask.numpy();w=t.w_syn.numpy();self.assertTrue(all(int(mask[e])==b and w[b,e]>1e-6 and F(float(w[b,e]))==g for b,entries in out.items() for e,g in entries))
if __name__=='__main__':unittest.main()
