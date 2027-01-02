import gzip,json,unittest
from pathlib import Path
from collections import defaultdict
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0,str(_Path(__file__).resolve().parent))
try:
    from benchmark_recurrent_voi import play,fit_table,scores,gate,GOALS,FEATURE_CAP
finally:
    _sys.path.pop(0)
HERE=Path(__file__).parent
class RecurVOI(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  with gzip.open(HERE/'RECURRENT_VOI_RESULTS.json.gz','rt') as f:cls.d=json.load(f)
 def test_actual_complete_trees_and_multi_goal(self):
  states=acts=0;mx=0
  def scan(n):
   nonlocal states,acts,mx
   states+=1;self.assertTrue(all(x['complete'] for x in n['modes'].values()))
   self.assertLessEqual(n['availability_work']+n['rich_fee']+4+2*len(n['actions']),FEATURE_CAP)
   for a in n['actions']:
    if 'child' in a:
     acts+=1;self.assertEqual(a['external'],17);d=a['child']['quality']-n['quality'];self.assertGreaterEqual(d,0);mx=max(mx,d);scan(a['child'])
  for rs in self.d['parts'].values():
   self.assertEqual(len(rs),64)
   for r in rs:scan(r['tree'])
  self.assertEqual((states,acts,mx),(3365,3109,3))
 def test_exact_oracle_enumeration(self):
  def candidate(n,k):
   z=[n['quality']]
   if k:
    for a in n['actions']:z.append(candidate(a['child'],k-1))
   return max(z)
  for rs in self.d['parts'].values():
   for r in rs:
    for k in (1,2):self.assertEqual(play(r['tree'],'oracle_free',k,r['seed'])['quality'],candidate(r['tree'],k))
 def test_actual_model_veto(self):
  d=self.d;self.assertTrue(d['opportunity_gate']);self.assertFalse(d['cal_pass'] or d['gate_pass'])
  tab,num=fit_table(d['parts']['fit'],d['champion']['2'],2)
  self.assertEqual(tab,{tuple(k):v for k,v in d['table']});self.assertEqual(num,d['cp_tests'])
  ok,z=gate(d['parts']['cal'],d['champion']['2'],2,tab);self.assertFalse(ok);self.assertEqual(z,d['cal_diagnostic']);self.assertEqual(z['switches'],0)
 def test_held_observable_root_ceiling(self):
  groups=defaultdict(list)
  for r in self.d['parts']['held']:
   n=r['tree'];k=tuple(tuple(sorted(a['features'].items())) for a in n['actions'])
   one=[n['quality']]+[a['child']['quality'] for a in n['actions']]
   two=[n['quality']]+[max([a['child']['quality']]+[z['child']['quality'] for z in a['child']['actions']]) for a in n['actions']]
   groups[k].append((one,two))
  self.assertEqual(len(groups),2)
  for i,expected in [(0,(65,93)),(1,(124,126))]:
   b=sum(max(sum(v[i][j] for v in g) for j in range(len(g[0][i]))) for g in groups.values())
   o=sum(max(v[i]) for g in groups.values() for v in g)
   self.assertEqual((b,o),expected)
if __name__=='__main__':unittest.main()
