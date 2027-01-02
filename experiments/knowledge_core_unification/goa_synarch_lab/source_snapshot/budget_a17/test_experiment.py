import unittest
from experiment import panel
class TestBudget(unittest.TestCase):
 def test_equal_qualified_outcomes(self):
  for target in ['random','cluster']:
   for local in [False,True]:
    for cap in [4,31]:
     r=panel(11,16,.0001,.2,.02,local,target,32,32,cap)['result']
     self.assertTrue(all(v['cert']==r['batch']['cert'] and v['wrong']==v['viol']==0 for v in r.values()))
 def test_base_preserved(self):
  r=panel(12,16,.0001,.2,.02,True,'random',32,32,0)['result']
  self.assertTrue(all(v['cert']==v['base_cert'] and v['pairs']==0 for v in r.values()))
 def test_counts(self):
  r=panel(13,16,.001,.2,.02,False,'random',32,32,31)['result']
  self.assertTrue(all(v['pairs']<=r['batch']['pairs'] for v in r.values()))
  self.assertTrue(all(v['budget_refusals']==r['batch']['budget_refusals'] for v in r.values()))
if __name__=='__main__':unittest.main()
