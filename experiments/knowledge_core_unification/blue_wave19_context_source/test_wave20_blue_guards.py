"""Wave20 regressions: no stale generation blessing or CAL-only promotion."""
import copy,json,lzma,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from . import wave22_ledger as ledger,wave22_experience_growth as growth
from .authority import issue
from .fixture import Source
from .wave22_guard import evaluate_gate
from .analyze_signed_native import summarize

class Owner:
 def __init__(self,pin):self.pin=pin
 def digest(self):return self.pin

class Guards(unittest.TestCase):
 def source(self):
  owner=Owner('a'*64);m=SimpleNamespace(current=lambda o:o.digest()=='a'*64,source_pin='f'*64,locations=(),method='local_shared_theta',charts=());return Source(owner,m,(),())
 def test_compile_generation_race(self):
  s=self.source()
  def r(o,c):o.pin='c'*64;return (),(),s.model.source_pin
  with patch.object(ledger,'read',r):
   with self.assertRaisesRegex(ValueError,'source changed'):ledger.compile_ledger(s,(),reader=r)
 def test_refit_and_append_generation_race(self):
  s=self.source();new=Owner('b'*64);L=issue(ledger.Ledger(s.owner.digest(),s.model.source_pin,ledger.query_pin(()),(),()))
  def r(o,c):o.pin='c'*64;return (),(),s.model.source_pin
  with patch.object(ledger,'read',r):
   with self.assertRaisesRegex(ValueError,'source changed'):ledger.refit(s,new,(),L,reader=r)
  new.pin='b'*64
  with patch.object(growth,'read',r):
   with self.assertRaisesRegex(ValueError,'source changed'):growth.advance(s,new,(),(),L)
 def test_duplicate_or_wrong_family_gate(self):
  r=[dict(case_id=str(i),family_id='cal_form'if i<4 else 'old_form',completed_correct=True,learned_eos=True)for i in range(19)];s={'rows':r};bad=copy.deepcopy(s);bad['rows'].append(bad['rows'][0]);self.assertRaises(RuntimeError,evaluate_gate,s,bad)
  bad=copy.deepcopy(s);bad['rows'][0]['family_id']='old_form';self.assertRaises(RuntimeError,evaluate_gate,s,bad)
 def test_signed_gate_only_and_full_raw(self):
  p=Path(__file__).parent/'wave21_evidence/native_rollouts.json.xz';d=json.loads(lzma.decompress(p.read_bytes()));a=summarize(d['balanced11303']);b=summarize(d['balanced11311'])
  self.assertEqual(a['total_actual_ticks'],4116);self.assertEqual(len(a['arms']),4);self.assertEqual(b['status'],'gate_only_complete');self.assertFalse(b['strong_native_gate']);self.assertEqual(b['total_actual_ticks'],1956)
  bad=copy.deepcopy(d['balanced11303']);bad['gate']['post']['rows'][0]['completed_correct']=not bad['gate']['post']['rows'][0]['completed_correct'];self.assertRaises(ValueError,summarize,bad)
if __name__=='__main__':unittest.main()
