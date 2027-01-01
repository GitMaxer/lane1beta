import itertools,random,unittest
from fractions import Fraction as F
from experiments.knowledge_core_unification.yellow.y619.mapping import exact_best,MAX_BITSET_UNITS,MAX_WORK
from .relative import exact_best_relative,widths
class Test(unittest.TestCase):
 def test_independent_exhaustive_and_exact_work_guard(self):
  rng=random.Random(628)
  for _ in range(500):
   opts=[{u:(F(rng.randrange(1,20),10),rng.randrange(10),F(rng.randrange(1,8),8)) for u in set(rng.randrange(1,15) for _ in range(rng.randrange(1,6)))} for _ in range(rng.randrange(1,5))];cap=rng.randrange(1,45);allv=[]
   for us in itertools.product(*[list(x) for x in opts]):
    if sum(us)<=cap:allv.append((sum(us),tuple((opts[i][u][0],u,opts[i][u][1]) for i,u in enumerate(us)),us))
   r=exact_best_relative(opts,cap);old=exact_best(opts,cap);self.assertEqual(r,old);self.assertFalse(r[2])
   if not allv:self.assertIsNone(r[0]);continue
   exp=min(allv,key=lambda x:(-x[0],x[1]));self.assertEqual(r[0]['total'],exp[0]);self.assertEqual(tuple(z[1] for z in r[0]['assignment']),exp[2]);self.assertEqual(r[3],sum(min(x) for x in opts))
   for budget in (0,1,3,7,r[1]-1,r[1],r[1]+1):self.assertEqual(exact_best_relative(opts,cap,budget),exact_best(opts,cap,budget))
 def test_empty_lower_and_old_absolute_cap_guard(self):
  x={1:(F(0),0,F(1))};self.assertEqual(exact_best_relative([{},x],3),exact_best([{},x],3));self.assertEqual(exact_best_relative([x,x],1),exact_best([x,x],1));self.assertEqual(exact_best_relative([x,x],MAX_BITSET_UNITS+1),exact_best([x,x],MAX_BITSET_UNITS+1));self.assertTrue(exact_best_relative([x,x],MAX_BITSET_UNITS+1)[2]);self.assertEqual(widths([x,x],MAX_BITSET_UNITS+1)['reason'],'old_absolute_cap_guard')
 def test_near_high_absolute_cap_zero_or_narrow_relative_width(self):
  a=MAX_BITSET_UNITS//4;opts=[{a:(F(1),j,F(1)),a+1:(F(0),j,F(1))} for j in range(4)];cap=MAX_BITSET_UNITS
  self.assertEqual(exact_best_relative(opts,cap),exact_best(opts,cap));self.assertEqual(widths(opts,cap)['relative_bits'],1);self.assertEqual(widths(opts,cap)['old_absolute_bits'],MAX_BITSET_UNITS+1)
  b=(cap-16)//4;opts=[{b+i:(F(i),j,F(1)) for i in range(6)} for j in range(4)];self.assertEqual(exact_best_relative(opts,cap),exact_best(opts,cap));self.assertEqual(widths(opts,cap)['relative_bits'],17)
 def test_lex_local_not_global_cost_tie_and_actual_option_order(self):
  # Largest exact total first; lexicographically best first fact even
  # if another solution has lower total squared cost. No changed objective.
  x={3:(F(0),1,F(1)),2:(F(1),0,F(1))};y={3:(F(0),0,F(1)),2:(F(100),1,F(1))};r=exact_best_relative([x,y],5);self.assertEqual(r,exact_best([x,y],5));self.assertEqual(r[0]['assignment'][0][1],3);self.assertEqual(r[0]['cost'],100)
  self.assertEqual(exact_best_relative([dict(reversed(list(x.items()))),y],5),exact_best([dict(reversed(list(x.items()))),y],5))
 def test_portable_archived_exact_summary(self):
  import json
  from pathlib import Path
  from experiments.knowledge_core_unification.yellow.y485.online import digest
  p=Path(__file__).with_name('summary.json');self.assertTrue(p.exists(),'compact actual archive receipt shipped, not raw arrays');a=json.loads(p.read_text());h=a.pop('sha');self.assertEqual(digest(a),h);self.assertEqual(a['actual_branch_assignment_regions'],120);self.assertEqual(a['old_work_same_count'],120);self.assertEqual(a['exact_same_witness_count'],120);self.assertEqual(a['full_result_byte_exact_count'],5);self.assertEqual(a['actual_exact_feasible_regions'],58);self.assertEqual(a['additional_native_ticks'],0);self.assertFalse(a['physical_authority']);self.assertFalse(a['production_activation']);self.assertTrue(all(x['same_complete_full_search_receipt'] for x in a['per_current']))
if __name__=='__main__':unittest.main()
