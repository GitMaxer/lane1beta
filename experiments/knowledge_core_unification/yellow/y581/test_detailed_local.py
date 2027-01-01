"""Optional local archive correspondence test; no detailed archive distributed."""
import os,json,unittest
from pathlib import Path
from .compact import compact
ROOT=Path(__file__).parent
class DetailedLocal(unittest.TestCase):
 @unittest.skipUnless(os.environ.get('Y581_DETAILED_LOCAL'),'local detailed native archive not supplied')
 def test_reconstruct_compact(self):
  p=Path(os.environ['Y581_DETAILED_LOCAL']);self.assertEqual(compact(p),json.loads((ROOT/'metrics.json').read_text()))
