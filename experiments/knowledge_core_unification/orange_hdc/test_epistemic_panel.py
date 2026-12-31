import unittest
import panel as rp
from epistemic_panel import expand
class EpistemicPanelTests(unittest.TestCase):
 def test_no_response_in_negative(self):
  q=expand(rp.source_panel);truth=rp.teacher_inventory(q,rp.observed_facts());new=[r for r in q if r.split in ('negative_train','negative_held')];self.assertEqual(len(new),13)
  for r in new:self.assertNotEqual(truth[r.source_id]['status'],'known');self.assertNotIn(b'unknown',r.raw)
if __name__=='__main__':unittest.main()
