import copy,json,sys,unittest
from pathlib import Path
from audit_phase_v2 import score_panel
P=Path(sys.argv.pop(1))
with P.open()as f:
 start=json.loads(next(f));panel=next(r for l in f if (r:=json.loads(l))['stage']=='panel' and any(not z['eventful']for z in r['ranks']))
case=next(x for x in start['cases'] if x['key']==panel['key'])
class T(unittest.TestCase):
 def test_diagnostic_argmax_not_answer(self):
  r=score_panel(panel,case);self.assertEqual(r['actual'],[]);self.assertEqual(r['eventless'],1);self.assertFalse(r['learned_eos']);self.assertFalse(r['exact'])
 def test_false_commit(self):
  r=copy.deepcopy(panel);r['actual']['raw_decisions'][0]['selected']=50256
  with self.assertRaises(RuntimeError):score_panel(r,case)
 def test_false_flag(self):
  r=copy.deepcopy(panel);r['ranks'][0]['eventful']=1
  with self.assertRaises(RuntimeError):score_panel(r,case)
if __name__=='__main__':unittest.main()
