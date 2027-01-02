import gzip,json,unittest
from pathlib import Path
try:
    from .benchmark_u16_multi_removal_voi import play,GRANT,CAP
except ImportError:
    from benchmark_u16_multi_removal_voi import play,GRANT,CAP
HERE=Path(__file__).parent
class MultiVOI(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  with gzip.open(HERE/'U16_MULTI_REMOVAL_VOI_RESULTS.json.gz','rt') as f:cls.d=json.load(f)
 def test_independent_current_tree_archive(self):
  seen=set();nodes=actions=0
  def scan(n):
   nonlocal nodes,actions
   nodes+=1
   self.assertEqual(n['quality'],n['hidden_correct'])
   self.assertNotIn('values',n)
   self.assertLessEqual(n['query_work'],3*CAP)
   self.assertTrue(all(x['role'] in ('a','b','mode') for x in n['features']))
   for a in n['actions']:
    actions+=1;self.assertEqual(a['external'],17)
    self.assertEqual(a['stage_work'],17+n['feature_fee']+a['child']['query_work'])
    self.assertLessEqual(a['stage_work'],GRANT)
    scan(a['child'])
  for part,rs in self.d['parts'].items():
   self.assertEqual(len(rs),16)
   for r in rs:
    self.assertNotIn(r['seed'],seen);seen.add(r['seed'])
    self.assertTrue(r['eligible']);scan(r['tree'])
  self.assertEqual((nodes,actions,len(seen)),(678,614,64))
 def test_oracle_literal_enumeration(self):
  for rs in self.d['parts'].values():
   for r in rs:
    t=r['tree']
    for k in (1,2):
     opts=[(t['quality'],0)] if not t['actions'] else []
     for a in t['actions']:
      ch=a['child']
      if k==1 or not ch['actions']:opts.append((ch['quality'],a['stage_work']))
      else:
       opts.extend((b['child']['quality'],a['stage_work']+b['stage_work']) for b in ch['actions'])
     expect=min(opts,key=lambda x:(-x[0],x[1]));z=play(t,'oracle',k,r['seed'])
     self.assertEqual((z['quality'],z['work']-t['query_work']),expect)
 def test_no_model_gate_and_ceiling(self):
  self.assertFalse(self.d['try_model']);self.assertFalse(self.d['gate_pass']);self.assertEqual(self.d['trained_candidates'],0)
  for part,expected in [('fit',1),('cal',1),('gate',0),('held',1)]:
   self.assertEqual(self.d['summary'][part]['2']['delta_champion']['oracle']['gain'],expected)
if __name__=='__main__':unittest.main()
