import unittest
from typed_filter import source_witness,choose
class Tests(unittest.TestCase):
 def setUp(self):
  self.raw=b'R08 mass 3 tags metal to R09 mass 7';self.pieces=(b' R',b'08',b' mass',b' 3',b' tags',b' metal',b' to',b' R',b'09',b' mass',b' 7');self.ids=tuple(range(11));self.spans=((0,3),(9,10),(24,27),(33,34))
 def test_actual_site_and_cardinality(self):
  # Include 4 protected sites with enough omitted non-protected positions.
  raw=b'R08 a mass 3 to x or and';p=(b' R',b'08',b' a',b' mass',b' 3',b' to',b' x',b' or',b' and');src=source_witness(raw,range(9),p,((0,3),(11,12)));s=[3,8]
  a,r=choose(src,s,'preserve');b,t=choose(src,s,'sham');self.assertEqual(len(a),len(b));self.assertEqual(set(r['added_sites']),set(src.protected)-set(r['stock_sites']));self.assertTrue(set(t['added_sites']).isdisjoint(src.protected));self.assertEqual(a,sorted(a));self.assertEqual(b,sorted(b));self.assertEqual(choose(src,s,'stock')[0],s)
 def test_refusal_no_matched_source_budget(self):
  src=source_witness(b'R08',range(2),(b' R',b'08'),((0,3),));self.assertEqual(choose(src,[],'preserve')[0],[]);self.assertEqual(choose(src,[],'sham')[0],[])
 def test_bad_bytes_and_stock_not_reconstructed(self):
  self.assertRaises(RuntimeError,source_witness,b'x',[1],[b'y'],((0,1),));src=source_witness(b'a a', [1,1],(b' a',b' a'),((0,1),));self.assertRaises(RuntimeError,choose,src,[1],'preserve')
if __name__=='__main__':unittest.main(verbosity=2)
