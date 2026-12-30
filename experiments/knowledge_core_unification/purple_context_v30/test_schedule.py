import unittest,panel
from schedule import interleave
class Tests(unittest.TestCase):
 def test_actual_exact_inventory_and_alt(self):
  q=panel.source_panel()
  for w in (1,2,3):
   a=interleave(q,w);b=panel.native_schedule(q,w)
   self.assertEqual({x.source_id for x in a},{x.source_id for x in b})
   self.assertEqual(len(a),24);self.assertTrue(all(x.context.literal!=y.context.literal for x,y in zip(a,a[1:])))
 def test_rotation_and_start(self):
  q=panel.source_panel();p=[interleave(q,w)for w in (1,2,3)]
  self.assertNotEqual(p[0],p[2]);self.assertNotEqual(p[0][0].context.literal,p[1][0].context.literal)
 def test_invalid_frozen_inventory(self):
  with self.assertRaises(ValueError):interleave(panel.source_panel(),0)
  with self.assertRaises(ValueError):interleave(panel.source_panel()[:-1][1:],1)
if __name__=="__main__":unittest.main()
