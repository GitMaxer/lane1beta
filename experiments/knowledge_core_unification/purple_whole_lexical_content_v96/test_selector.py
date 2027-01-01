"""Focused tests with actual GPT2 byte alphabet; no simulated learned state."""
import os,unittest
from pathlib import Path
from sidecar import Codec,Sidecar,ScopeTicket
from selector import select
from run import Flat,nt,StockProxy,stock,support

class WholeLexical(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  p=Path(os.environ['P96_GPT2_ASSETS']);cls.codec=Codec(p/'vocab.json',p/'merges.txt');nt._init_bpe_worker(str(p/'vocab.json'),str(p/'merges.txt'));cls.proxy=StockProxy(cls.codec)
 def build(self,text):
  ids=Flat.encode_text(None,text);s=Sidecar(self.codec,ids,text.encode(),'flat_prefix','test');return s,select(s,s.ticket_fixture(),Flat.CONTENT_STOP)
 def test_opal_fragment(self):
  s,x=self.build('opal blue');self.assertEqual(x.status,'COMPLETE');self.assertEqual(x.ids,tuple(s.ids));self.assertEqual(x.ids[:2],(1034,282));self.assertNotIn(1034,stock(self.proxy,list(s.ids),True));self.assertNotIn(282,stock(self.proxy,list(s.ids),True));self.assertTrue(x.words[0].whitespace_overhang)
 def test_repeat_order_sites(self):
  s,x=self.build('opal after opal sapphire');self.assertEqual(x.ids,tuple(s.ids));self.assertEqual(x.ids.count(1034),2);self.assertEqual(tuple(s.ids[i]for i in x.sites),x.ids);self.assertEqual(x.sites,tuple(sorted(set(x.sites))))
 def test_logical(self):
  s,x=self.build('not opal before blue');self.assertEqual([w.text for w in x.words if w.classification=='logical'],['not','before']);self.assertEqual(x.ids,tuple(s.ids))
 def test_empty(self):
  _,x=self.build('the a');self.assertEqual(x.status,'NO_CONTENT');self.assertEqual(x.ids,());self.assertEqual(x.sites,())
 def test_numeric(self):
  s,x=self.build('42 A1');self.assertEqual(x.ids,tuple(s.ids));self.assertEqual([w.classification for w in x.words],['content','content'])
 def test_utf8_complete(self):
  s,x=self.build('Ира не Лев');self.assertEqual(x.status,'COMPLETE');self.assertEqual(x.words[0].text,'Ира');self.assertEqual(x.words[-1].text,'Лев');self.assertEqual(x.words[1].classification,'short_unqualified');self.assertGreater(len(x.words[0].support_ids),1)
 def test_ambiguous_nonwhite(self):
  # Actual legal GPT2 token IDs in a deliberately noncanonical observed
  # sequence (not claimed native tokenizer output): apostrophe+re / turn.
  turn=next(i for i in range(50256)if self.codec.token_bytes(i)==b'turn');s=Sidecar(self.codec,[821,turn],None,'presented_only','ambiguous');x=select(s,s.ticket_fixture(),Flat.CONTENT_STOP);self.assertEqual(x.status,'REFUSE_AMBIGUOUS');self.assertEqual(x.words[0].text,'return');self.assertEqual(x.ids,());self.assertEqual(x.sites,())
 def test_cross_scope(self):
  s,_=self.build('opal');with_bad=ScopeTicket('different',s.ticket_fixture().packet_pin)
  with self.assertRaises(ValueError):select(s,with_bad,Flat.CONTENT_STOP)
 def test_invalid_partial_and_eos(self):
  for ids in ([12466],[50256]):
   with self.assertRaises(ValueError):Sidecar(self.codec,ids,None,'presented_only','bad')
 def test_order_does_not_fix_stock_sdr(self):
  _,a=self.build('opal blue');_,b=self.build('blue opal');self.assertNotEqual(a.ids,b.ids);self.assertTrue(support(a.ids).equal(support(b.ids)))

if __name__=='__main__':unittest.main()
