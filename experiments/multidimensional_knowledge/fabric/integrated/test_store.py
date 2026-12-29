import unittest
from knowledge_store import *
class Tests(unittest.TestCase):
 def test_scope_and_idempotence(self):
  st=Store();a=Event("a","e","s",-1,"append",((0,1),));b=Event("b","e","s",-1,"append",((0,2),))
  self.assertEqual(st.apply(a),st.apply(a));st.apply(b);self.assertEqual(st.exact_lookup("a",((0,1),)),("s",));self.assertEqual(st.exact_lookup("b",((0,1),)),())
 def test_update_history(self):
  st=Store();st.apply(Event("a","e","s",-1,"append",((0,1),)));st.apply(Event("a","f","s",0,"correct",((0,2),)))
  self.assertEqual(st.history[("a","s",0)].axes[0],1);self.assertEqual(st.exact_lookup("a",((0,1),)),());self.assertEqual(st.exact_lookup("a",((0,2),)),("s",))
 def test_refine_conflict_atomic(self):
  st=Store();old=st.apply(Event("a","e","s",-1,"append",((0,1),)))
  with self.assertRaises(ValueError):st.apply(Event("a","f","s",0,"refine",((1,2),(0,3))))
  self.assertEqual(st.latest[("a","s")],old);self.assertEqual(len(st.events),1);self.assertEqual(st.exact_lookup("a",((1,2),)),())
 def test_absence_vs_unknown(self):
  st=Store();st.apply(Event("a","e","s",-1,"append",((0,ABSENT),),(("r",ABSENT),)))
  self.assertEqual(st.query("a","s","r").kind,"observed_absence");self.assertEqual(st.query("a","s","t").kind,"unknown");self.assertEqual(st.exact_lookup("a",((0,ABSENT),)),("s",));self.assertEqual(st.latest[("a","s")].axes[1],UNKNOWN)
 def test_tombstone(self):
  st=Store();st.apply(Event("a","e","s",-1,"append",((0,1),)));st.apply(Event("a","f","s",0,"retract"));self.assertEqual(st.exact_lookup("a",((0,1),)),());self.assertEqual(st.query("a","s","r").kind,"unknown")
  with self.assertRaises(ValueError):st.apply(Event("a","g","s",1,"refine",((1,2),)))
 def test_history_cap(self):
  st=Store(1);st.apply(Event("a","e","s",-1,"append"));self.assertEqual(st.apply(Event("a","e","s",-1,"append")).rev,0)
  with self.assertRaises(ValueError):st.apply(Event("a","f","t",-1,"append"))
 def test_source_overlap(self):
  st=Store()
  with self.assertRaises(ValueError):st.qualify("a","r",0,["x"],["x"])
if __name__=='__main__':unittest.main()
