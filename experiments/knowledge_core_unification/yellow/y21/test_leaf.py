import unittest,dataclasses,torch
import leaf as el
import panel as rp
from pilot_scope import LiteralOccurrence,Registry
class Test(unittest.TestCase):
 def setUp(self):
  self.event=next(e for e in rp.source_panel()if e.source_id=='train-0-0-giver-0')
  a=rp.cue_receipt(self.event,LiteralOccurrence);b=self.event.context
  c=LiteralOccurrence(rp.SCOPE,self.event.source_id,0,'ctx',self.event.raw,b.start,b.end,b.role,'place',b.literal)
  self.a=a;self.b=c;self.p=el.derive(self.event,a,c)
 def test_derived(self):
  a,b=self.p;self.assertEqual(a.identity,self.a.identity);self.assertEqual(a.raw,self.a.raw);self.assertEqual(a.scope,b.scope);self.assertNotEqual(a.scope,self.a.scope);self.assertEqual(a.source_id,self.a.source_id)
 def test_bad_context(self):
  with self.assertRaises(RuntimeError):el.derive(self.event,self.a,dataclasses.replace(self.b,source_id='wrong'))
 def test_unknown(self):
  e=next(e for e in rp.source_panel()if e.source_id=='neg-conflicting-relation');self.assertIsNone(el.leaf_scope(e))
 def test_geometry(self):
  a=torch.randn(64);a=a/a.norm()
  for m in el.MODES:
   for c in rp.CONTEXTS:
    for t in (True,False):
     q,rot=el.geometry(a,c,m,t)
     should=m in ('leaf_geometry','leaf_swap')and (c==rp.CONTEXTS[1])!=(m=='leaf_swap' and t)
     self.assertEqual(rot,should)
     self.assertAlmostEqual(float(q.norm()),float(a.norm()),places=6)
     if rot:self.assertAlmostEqual(float(a@q),0.,places=6)
     else:self.assertIs(q,a)
 def test_revocation_exact_pair(self):
  w=el.EventWriter.__new__(el.EventWriter);w.mode21='leaf_geometry';w.registry=Registry();w.leaf_registry=Registry();sid=self.event.source_id;w.events={sid:self.event};w.receipts={sid:(self.a,self.b)};w.leaves={sid:self.p}
  for r in w.receipts[sid]:w.registry.add(r)
  for r in w.leaves[sid]:w.leaf_registry.add(r)
  self.assertTrue(w.leaf_current(sid));w.leaf_registry.revoke(self.p[1].occurrence_id);self.assertFalse(w.leaf_current(sid));self.assertTrue(w.registry.current(self.b))
 def test_copied_receipt_denied(self):
  r=Registry();r.add(self.a);self.assertTrue(el.current_exact(r,self.a));self.assertFalse(el.current_exact(r,dataclasses.replace(self.a)))
if __name__=='__main__':unittest.main()
