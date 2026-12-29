import unittest
from online_algebra import *
class Tests(unittest.TestCase):
 def test_schema_stable(self):
  s=Schema();old=s.ids.copy();v=s.add(3);self.assertEqual(v,16);self.assertTrue(all(s.ids[k]==x for k,x in old.items()))
 def test_unknown_no_mutation(self):
  s=Schema();b=OnlineBasis(s)
  with self.assertRaises(ValueError):b.apply("e","s","append",-1,(99,)*12,2)
  self.assertEqual(len(b.events),0)
 def test_contradiction_restore(self):
  s=Schema();b=OnlineBasis(s);x=(0,)*12
  b.apply('e','s','append',-1,x,1);b.apply('f','t','append',-1,x,1);self.assertTrue(b.valid.all())
  b.apply('c','t','correct',0,y=2);self.assertFalse(b.valid.any())
  b.apply('d','t','correct',1,y=1);self.assertTrue(b.valid.all());self.assertEqual(b.stats["nonbasis_repair"],2)
 def test_retract_basis(self):
  s=Schema();b=OnlineBasis(s);x=(0,)*12
  b.apply('e','s','append',-1,x,1);b.apply('f','t','append',-1,x,1);b.apply('r','s','retract',0)
  self.assertEqual(b.basis_sources,['t']);self.assertEqual(b.stats['basis_rebuild'],1)
if __name__=='__main__':unittest.main()
