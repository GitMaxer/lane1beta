import unittest
from witness_fabric import *
class Tests(unittest.TestCase):
 def setUp(self):self.f=WitnessFabric()
 def add(self,w,g,v,scope="A",field="parent"):
  return self.f.apply(WitnessEvent(scope,w,"s",w,g,-1,"append",((field,v),)))
 def test_provenance(self):
  self.add("a","g",1);self.add("b","g",1)
  c=self.f.claims("A","s","parent");self.assertEqual(c.independent,1);self.assertFalse(c.eligible);self.assertEqual(len(c.refs),2)
  self.add("c","h",1);self.assertTrue(self.f.claims("A","s","parent").eligible)
  self.add("d","h",2);self.assertEqual(self.f.claims("A","s","parent").kind,"conflict")
  self.assertEqual(self.f.lookup("A","parent",1,True),())
  self.f.apply(WitnessEvent("A","r","s","d","h",0,"retract"))
  self.assertTrue(self.f.claims("A","s","parent").eligible)
  self.assertEqual(self.f.lookup("A","parent",1,True),("s",))
 def test_scope_and_absence(self):
  self.add("a","g",ABSENT);self.add("a","g",1,"B")
  self.assertEqual(self.f.claims("A","s","parent").kind,"observed_absence")
  self.assertEqual(self.f.claims("A","s","leaf").kind,"unknown")
  self.assertEqual(self.f.claims("B","s","parent").values,(1,))
 def test_atomic(self):
  s=self.add("a","g",1)
  state=(len(self.f.events),dict(self.f.latest),self.f.lookup("A","parent",1))
  for e in [WitnessEvent("A","a","s","a","g",-1,"append",(("parent",2),)),WitnessEvent("A","new","s","a","h",0,"replace",(("parent",2),)),WitnessEvent("A","new","s","a","g",9,"retract"),WitnessEvent("A","new","s","a","g",0,"replace",(("parent",2),("parent",3)))]:
   with self.assertRaises(ValueError):self.f.apply(e)
  self.assertEqual(state,(len(self.f.events),dict(self.f.latest),self.f.lookup("A","parent",1)))
  self.f.apply(WitnessEvent("A","r","s","a","g",0,"retract"))
  self.assertIs(self.f.apply(WitnessEvent("A","a","s","a","g",-1,"append",(("parent",1),))),s)
  self.assertEqual(self.f.claims("A","s","parent").kind,"unknown")
 def test_revision(self):
  s=self.add("a","g",1)
  n=self.f.apply(WitnessEvent("A","r","s","a","g",0,"replace",(("leaf",2),)))
  self.assertEqual(n.rev,1);self.assertEqual(self.f.claims("A","s","parent").kind,"unknown")
  self.assertEqual(self.f.history["A","s","a",0],s)
  self.assertEqual(self.f.claims("A","s","leaf").refs,(("a",1,"r"),))
if __name__=="__main__":unittest.main()

class DomainTests(unittest.TestCase):
 def test_invalid_evidence_refused(self):
  f=ScopedWitnessFabric();x=tuple((f"x{i}",0)for i in range(A))
  for subj,claims in [("bad_coord",x[1:]+(("x0",16),("law",0))),("bad_endpoint",x+(("law",9),))]:
   for w in ("a","b"):
    f.apply(WitnessEvent("A",subj+w,subj,w,w,-1,"append",claims))
   self.assertIsNone(f.evidence_row("A",subj,"law"))
   self.assertEqual(f.claims("A",subj,"law").kind,"observed")
