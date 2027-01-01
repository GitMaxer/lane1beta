import itertools,random,unittest
from fractions import Fraction as F
from experiments.knowledge_core_unification.yellow.y619.mapping import exact_best,MAX_BITSET_UNITS
from .minimax import minimax_at_total
class Test(unittest.TestCase):
 def test_exact_minimax_distinct_from_existing_lex_witness(self):
  x={3:(F(0),0,F(1)),2:(F(1),0,F(1))};y={3:(F(0),1,F(1)),2:(F(100),1,F(1))};old=exact_best([x,y],5)[0];self.assertEqual(tuple(a[1] for a in old['assignment']),(3,2));r=minimax_at_total([((0,1),[x,y])],5,F(100));self.assertEqual(r['status'],'strict_nominal_minimax_gain');self.assertEqual(r['best_squared'],1);self.assertEqual(tuple(a[1] for a in r['witness']['assignment']),(2,3));self.assertEqual(r['witness']['total'],5)
 def test_no_gain_retain_original_and_unknown_guard(self):
  x={1:(F(1),0,F(1)),2:(F(9),0,F(1))};y={1:(F(1),1,F(1)),2:(F(9),1,F(1))};a=[((0,1),[x,y])];r=minimax_at_total(a,2,F(1));self.assertEqual(r['status'],'no_strict_gain_keep_original');self.assertIsNone(r['witness']);x={1:(F(0),0,F(1)),2:(F(1),0,F(1))};y={1:(F(1),1,F(1)),2:(F(0),1,F(1))};r=minimax_at_total([((0,1),[x,y])],3,F(1),0);self.assertEqual(r['status'],'bounded_unknown_refusal');self.assertIsNone(r['witness']);
  with self.assertRaises(ValueError):minimax_at_total(a,MAX_BITSET_UNITS+1,F(9))
 def test_independent_exhaustive_fixed_total_threshold(self):
  rng=random.Random(633);tested=0;gains=ties=0
  for _ in range(400):
   n=rng.randrange(1,5);bs=tuple(range(n));assignments=[];allv=[]
   for i,br in enumerate(itertools.permutations(bs)):
    if i>=5:break
    opts=[{u:(F(rng.randrange(0,12)**2,9),j,F(1)) for u in set(rng.randrange(1,9) for _ in range(rng.randrange(1,5)))} for j in range(n)];assignments.append((br,opts))
    for us in itertools.product(*[list(x) for x in opts]):allv.append((sum(us),max(opts[j][u][0] for j,u in enumerate(us)),i,us))
   original=rng.choice(allv);total,upper,_,_=original;at=[x for x in allv if x[0]==total];best=min(x[1] for x in at);r=minimax_at_total(assignments,total,upper);self.assertEqual(r['best_squared'],best);tested+=1
   if best==upper:self.assertEqual(r['status'],'no_strict_gain_keep_original');self.assertIsNone(r['witness']);ties+=1
   else:
    self.assertEqual(r['status'],'strict_nominal_minimax_gain');w=r['witness'];i=w['index'];us=tuple(x[1] for x in w['assignment']);opts=assignments[i][1];self.assertEqual(sum(us),total);self.assertEqual(max(opts[j][u][0] for j,u in enumerate(us)),best);self.assertEqual(i,min(x[2] for x in at if x[1]==best));gains+=1
  self.assertEqual(tested,400);self.assertGreater(gains,0);self.assertGreater(ties,0)
 def test_threshold_tie_assignment_deterministic(self):
  x={1:(F(1),0,F(1)),2:(F(9),0,F(1))};y={1:(F(1),1,F(1)),2:(F(9),1,F(1))};a=[((1,0),[x,y]),((0,1),[x,y])];r=minimax_at_total(a,2,F(9));self.assertEqual(r['best_squared'],1);self.assertEqual(r['witness']['branches'],(1,0));self.assertEqual(r['witness']['total'],2)
 def test_portable_actual_archive_exact_summary(self):
  import json
  from pathlib import Path
  from experiments.knowledge_core_unification.yellow.y485.online import digest
  a=json.loads(Path(__file__).with_name('summary.json').read_text());sha=a.pop('sha');self.assertEqual(digest(a),sha);self.assertEqual(a['actual_original_numeric_groups'],5);self.assertEqual(a['exact_fixed_mass_optimization_groups'],5);self.assertEqual(a['strict_nominal_headroom_gain_groups'],4);self.assertEqual(a['ties_keep_original'],1);self.assertEqual(a['bounded_unknown_refusal'],0);self.assertTrue(all(x['exact_fixed_mass'] for x in a['rows']));self.assertTrue(all(x['alternative'] is None or x['old_exact_nominal_Q22']==x['alternative']['exact_nominal_Q22'] and x['old_full_pending_Q22']==x['alternative']['full_pending_Q22'] for x in a['rows']));self.assertEqual(a['additional_native_ticks'],0);self.assertTrue(a['actual_literal_preview_guard_required']);self.assertFalse(a['physical_authority'])
if __name__=='__main__':unittest.main()
