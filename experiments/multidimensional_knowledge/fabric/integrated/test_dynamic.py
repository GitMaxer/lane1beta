import unittest
from dynamic_fabric import *
class Tests(unittest.TestCase):
 def test_scope_atom(self):
  f=Fabric();f.init_scope("a");f.init_scope("b");h=f.init_head("a","r");self.assertEqual(f.add_atom("a",3),16);self.assertEqual(f.store.schemas["b"].counts[3],16);self.assertEqual(len(h.basis.schema.ids),193)
 def test_invalid_atom_no_mutation(self):
  f=Fabric();f.init_scope("a")
  with self.assertRaises(ValueError):f.apply(Event("a","e","s",-1,"append",((3,16),)))
  self.assertEqual(len(f.store.events),0)
 def test_fact_dependency(self):
  f=Fabric();f.init_scope("a");h=f.init_head("a","r");k=f.init_head("a","q")
  s=f.apply(Event("a","e","s",-1,"append",tuple((a,0)for a in range(12)),(("r",1),("q",2))))
  f.enroll("a","r","s","fit");f.enroll("a","q","s","fit");h.dirty=k.dirty=False
  f.apply(Event("a","f","s",0,"correct",(),(("r",3),)))
  self.assertTrue(h.dirty);self.assertFalse(k.dirty)
 def test_no_enroll_twice(self):
  f=Fabric();f.init_scope("a");f.init_head("a","r");f.apply(Event("a","e","s",-1,"append",tuple((a,0)for a in range(12)),(("r",1),)));f.enroll("a","r","s","fit")
  with self.assertRaises(ValueError):f.enroll("a","r","s","qual")
if __name__=='__main__':unittest.main()
