import unittest
from ..purple_hkb_public_interface_jan01.test_interface import boot,add
from ..purple_hkb_unified_carrier_jan01.test_bridge import compact,sample
from .session import Session
from .session_v2 import SessionV2
class Tests(unittest.TestCase):
 def test_exact_v2_and_graph_epoch(self):
  for t in ('stock','hybrid','budget','compact','flat'):
   w,b=boot(t,20443)if t in ('stock','hybrid','budget')else compact(20443,t);q,r=sample(w);x=Session(b);y=SessionV2(b);self.assertEqual(x.propose(r,top_k=1),y.propose(r,top_k=1));self.assertEqual(y.propose(r)[0],b.propose(r));b.write((add(w)[0],));self.assertFalse(x.current());self.assertFalse(y.current());self.assertEqual(SessionV2(b).propose(r)[0],b.propose(r))
 def test_exact_content_hash_not_cached_boolean(self):
  for t in ('stock','compact'):
   w,b=boot(t,20445)if t=='stock'else compact(20445,t);q,r=sample(w);s=SessionV2(b);p=s.pages[0];attr='signal'if t=='stock'else'payload';old=getattr(p,attr);object.__setattr__(p,attr,bytes([old[0]^1])+old[1:]);self.assertFalse(s.current());self.assertRaises(ValueError,s.propose,r);object.__setattr__(p,attr,old);self.assertTrue(s.current())
 def test_internal_page_pins_and_guard_current(self):
  w,b=compact(20447);q,r=sample(w);s=SessionV2(b);p=s.pages[0];old=b._page_pins[id(p)];b._page_pins[id(p)]=(p,'0'*64);self.assertFalse(s.current());b._page_pins[id(p)]=old;self.assertTrue(s.current());self.assertRaises(ValueError,w.body.write,add(w)[0].packet);self.assertFalse(s.current())
