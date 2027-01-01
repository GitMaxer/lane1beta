import json,unittest
from pathlib import Path
P=Path(__file__).parent
class Test(unittest.TestCase):
 def test_summary(self):
  r=[json.loads((P/f'{s}.compare.json').read_text()) for s in (28221,28223,28227)]
  self.assertEqual([x['status'] for x in r],['FIT_solver_refused','complete','complete'])
  self.assertEqual(sum(x['committed'] for x in r),347)
  self.assertEqual(sum(x['speculative'] for x in r),53)
  a=[y for x in r for y in x['arms']]
  self.assertEqual(sum(x['actual'] for x in a),31)
  self.assertEqual(sum(x['avoided_confirmed_local_clone_calls'] for x in a),92)
  self.assertEqual(sum(x['field']=='qualified_support_assisted' for x in a),4)
 def test_bench(self):
  r=json.loads((P/'local_bench.json').read_text())
  self.assertEqual(sum(x['pairs'] for x in r['rows']),216)
  self.assertTrue(all(x['speedup']>0 for x in r['rows']))
