import gzip,json,unittest
from pathlib import Path
from hashlib import sha256
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0,str(_Path(__file__).resolve().parent))
try:
    from benchmark_u16_switch_cohort import freeze,cohort_summary,broad_summary
    from benchmark_u16_tight_reach_voi import policy,choose
finally:
    _sys.path.pop(0)
HERE=Path(__file__).parent
class Cohort(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  with gzip.open(HERE/'U16_SWITCH_COHORT_RESULTS.json.gz','rt') as f:cls.d=json.load(f)
  cls.champ,cls.tab=freeze(HERE/'U16_FROZEN_SWITCH_POLICY.json')
 def test_frozen_hash_and_exact_prescreen(self):
  p=json.loads((HERE/'U16_FROZEN_SWITCH_POLICY.json').read_text())
  self.assertEqual(p['source_raw_gzip_sha256'],sha256((HERE/'U16_TIGHT_REACH_VOI_RESULTS.json.gz').read_bytes()).hexdigest())
  self.assertEqual(self.d['preaction_parity_previous'],16)
  seeds=set()
  for part,n in [('cohort',640),('broad',192)]:
   rs=self.d[part];self.assertEqual(len(rs),n)
   for r in rs:
    self.assertNotIn(r['seed'],seeds);seeds.add(r['seed'])
    if not r['eligible']:continue
    a,sw=policy(r,self.champ,self.tab);self.assertEqual((a,sw),(r['policy_action'],r['switched']))
    self.assertEqual(choose(r,self.champ),r['champion_action'])
    acts=[i for i,x in enumerate(r['actions']) if 'gain' in x]
    if part=='cohort':
     self.assertEqual(acts,sorted({r['champion_action'],a}) if sw else [])
    else:self.assertEqual(acts,list(range(len(r['actions']))))
    if sw:self.assertEqual((r['actions'][r['champion_action']]['features']['upper'],r['actions'][a]['features']['upper']),(1,1))
 def test_actual_complete_certificates_and_reach(self):
  n=unaffected=affected=new=0
  for r in self.d['cohort']+self.d['broad']:
   if not r['eligible']:continue
   self.assertEqual(r['bound_errors'],[])
   for a in r['actions']:
    if 'gain' not in a:continue
    n+=1;unaffected+=a['unaffected'];affected+=a['affected'];new+=a['new_slots_affected']
    self.assertLessEqual(a['features']['guaranteed'],a['gain']);self.assertLessEqual(a['gain'],a['features']['upper'])
  self.assertEqual((n,unaffected,affected,new),(660,1320,660,764))
 def test_conditional_gate_and_broad_not_promoted(self):
  c=cohort_summary(self.d['cohort']);b=broad_summary(self.d['broad'],self.champ,self.tab)
  self.assertEqual(c,self.d['cohort_summary']);self.assertEqual(b,self.d['broad_summary'])
  self.assertTrue(c['conditional_gate']);self.assertEqual((c['switches'],c['gain'],c['losses']),(42,20,0));self.assertLessEqual(c['loss_upper'],.20)
  self.assertEqual(b['delta_champ']['learn']['gain'],6);self.assertEqual(b['risk_descriptive_shift_only']['switched_loss_owners'],0)
  self.assertGreater(b['risk_descriptive_shift_only']['loss_upper'],.20)
  self.assertFalse(self.d['production_admitted']);self.assertTrue(self.d['previous_cal_veto_preserved'])
if __name__=='__main__':unittest.main()
