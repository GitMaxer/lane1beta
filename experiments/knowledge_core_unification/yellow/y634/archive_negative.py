"""Read-only actual gate adversarial fixtures; original raw never changed."""
import argparse,json,tempfile,unittest,copy
from pathlib import Path
from experiments.knowledge_core_unification.yellow.y634.gate import gate
class GateArchive(unittest.TestCase):
 def test_valid(self):self.assertEqual(gate(prior,retry)['current_source_attempts'],0)
 def reject(self,fn):
  x=json.loads(retry.read_bytes());fn(x)
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'mutated.json';p.write_text(json.dumps(x))
   with self.assertRaises((ValueError,AssertionError,KeyError)):gate(prior,p)
 def test_other_error(self):self.reject(lambda x:x.__setitem__('error','ValueError: current physical mismatch'))
 def test_hidden_current_scope(self):self.reject(lambda x:x.__setitem__('diag',{}))
 def test_held_attempt(self):self.reject(lambda x:x.__setitem__('held',[{}]))
 def test_bridge_numeric_change(self):self.reject(lambda x:x['B_bridge'].__setitem__('old_output_max_drift',1.0))
 def test_historical_values_change(self):self.reject(lambda x:x['historical_A']['carrier'][0]['receipt'].__setitem__('values','00'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('prior',type=Path);p.add_argument('retry',type=Path);a=p.parse_args();prior=a.prior;retry=a.retry;unittest.main(argv=['test_gate_archive'])
