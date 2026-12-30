"""Small adversarial tests of raw panel adapter; use archived actual row, no owner."""
import copy,json,sys,unittest
from pathlib import Path
from audit_phase import score_panel
RAW=Path(sys.argv.pop(1))
with RAW.open() as f:
 start=json.loads(next(f));panel=next(x for l in f if (x:=json.loads(l))['stage']=='panel')
case=next(x for x in start['cases'] if x['key']==panel['key'])
class Tests(unittest.TestCase):
 def test_original(self): self.assertGreater(score_panel(panel,case)['read_count'],0)
 def test_bad_score(self):
  r=copy.deepcopy(panel);r['ranks'][0]['score_f32_sha256']='0'*64
  with self.assertRaises(RuntimeError):score_panel(r,case)
 def test_bad_ticks(self):
  r=copy.deepcopy(panel);r['actual']['physical_ticks']+=1
  with self.assertRaises(RuntimeError):score_panel(r,case)
 def test_bool_type(self):
  r=copy.deepcopy(panel);r['ranks'][0]['eventful']=1
  with self.assertRaises(RuntimeError):score_panel(r,case)
 def test_bad_source(self):
  d=dict(case,prompt='different source')
  with self.assertRaises(RuntimeError):score_panel(panel,d)
if __name__=='__main__':unittest.main()
