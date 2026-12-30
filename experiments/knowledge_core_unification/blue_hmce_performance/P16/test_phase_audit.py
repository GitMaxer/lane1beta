"""Actual archive adapter adversarial tests, never a native owner."""
import copy,json,sys,unittest
from pathlib import Path
from audit_v12e import lesson,free_first
RAW=Path(sys.argv.pop(1))
with RAW.open() as f:
 start=json.loads(next(f));rows=[json.loads(l)for l in f]
p=next(r for r in rows if r['stage']=='phase_pair')
x=next(z for z in start['probe'] if z['key']==p['source'])
f=next(r['panel']for r in rows if r['stage']=='free_phase'and r['source']==p['source']and r['mode']==p['mode'])
class Tests(unittest.TestCase):
 def test_original(self): self.assertEqual(len(lesson(p['teacher'],x,p['starting_raw'],p['actual_teacher_post_before_discard'])['positions']),2)
 def test_wrong_pre_W(self):
  with self.assertRaises(RuntimeError):lesson(p['teacher'],x,dict(p['starting_raw'],W='0'*64),p['actual_teacher_post_before_discard'])
 def test_wrong_teacher_target(self):
  t=copy.deepcopy(p['teacher']);t['writer'][0]['teacher_target']+=1
  with self.assertRaises(RuntimeError):lesson(t,x,p['starting_raw'],p['actual_teacher_post_before_discard'])
 def test_wrong_free_read(self):
  q=copy.deepcopy(f);q['ranks'][0]['feature_sha256']='0'*64
  with self.assertRaises(RuntimeError):free_first(q)
 def test_wrong_source(self):
  with self.assertRaises(RuntimeError):lesson(p['teacher'],dict(x,prompt='wrong source'),p['starting_raw'],p['actual_teacher_post_before_discard'])
if __name__=='__main__':unittest.main()
