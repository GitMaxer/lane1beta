import unittest
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Page,values,_directory
from experiments.knowledge_core_unification.hkb.sealed_read import SealedMemory
from dataclasses import replace
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.hkb.lattice import Field
from fixture import make
from uncertainty import BatchBank,Policy,accept
class Tests(unittest.TestCase):
 def setUp(self):
  self.body,self.m,self.seal,self.banks,self.samples,self.write,self.places,self.ids,self.rev,self.code=make(55001,"test",256)
  self.bank=self.banks[self.places[0],"agent"]
  self.cue=self.code[self.places[0],"agent"][4]
 def test_candidate(self):
  f=self.bank.score(self.cue,"scalar")
  self.assertEqual(f.best[5],self.ids[4]);self.assertEqual(f.status,"scored")
  frame=self.bank.read(self.cue,"scalar",Policy(.6,0.,1.,1.))
  self.assertIsNone(frame.source_fact);self.assertEqual(frame.proposal[5],self.ids[4]);self.assertFalse(frame.execution_permitted or frame.source_authority)
 def test_mixed(self):
  from fixture import mix
  cue=mix(self.code[self.places[0],"agent"][2],self.code[self.places[0],"agent"][3])
  s=self.bank.score(cue,"scalar")
  self.assertGreater(s.mixture_gain,.001)
  self.assertFalse(accept(s,Policy(1.,0.,1.,.001)))
 def test_unknown_and_foreign(self):
  self.assertEqual(self.bank.score(Field(()),"scalar").status,"unknown_cue")
  other,*_=make(55001,"test",256)
  b=BatchBank(self.seal,other,self.places[0],"sense","agent","patient")
  self.assertEqual(b.score(self.cue,"scalar").status,"foreign")
 def test_source_separate_and_stale(self):
  key=(*self.places[0],"sense","agent",self.ids[4],"patient")
  packet=_probe(key).wire();original=self.body.read(packet)
  frame=self.bank.read(self.cue,"scalar",Policy(.8,0.,1.,1.),fact_packet=packet,fact_frame=original)
  self.assertEqual(frame.source_fact["identity"],self.rev[4])
  self.assertEqual(frame.proposal[5],self.ids[4])
  self.write(self.places[0],self.ids[4],self.rev[4],Field(()),self.code[self.places[0],"agent"][5],"event-0-4","test-55001-witness-A",1)
  frame=self.bank.read(self.cue,"scalar",Policy(1.,0.,1.,1.),fact_packet=packet,fact_frame=original)
  self.assertEqual(frame.reason,"stale");self.assertIsNone(frame.source_fact);self.assertIsNone(frame.proposal)
 def test_exact_tie_never_promoted_even_permissive_policy(self):
  cue=self.code[self.places[0],"agent"][0];p=Policy(1.,0.,1.,1.)
  for method in ("scalar","robust","recurrent"):
   f=self.bank.score(cue,method)
   self.assertLessEqual(f.margin,1e-8)
   self.assertFalse(accept(f,p))
 def test_actual_revocation(self):
  key=(*self.places[0],"sense","agent",self.ids[4],"patient")
  packet=_probe(key).wire();original=self.body.read(packet)
  self.body.revoke(original.pins[0]);f=self.bank.read(self.cue,"scalar",Policy(1.,0.,1.,1.),fact_packet=packet,fact_frame=original)
  self.assertEqual(f.reason,"stale");self.assertIsNone(f.source_fact)
  fresh=self.m.refresh();b=BatchBank(self.seal.reseal(fresh),self.body,self.places[0],"sense","agent","patient")
  self.assertNotIn(key,b.storage)
 def test_rehashed_missing_duplicate_is_not_certified(self):
  key=(*self.places[0],"sense","agent","test-55001-duplicate","patient")
  pages=[]
  for p in self.m.pages:
   if not any(s.key==key for s in p.slots):pages.append(p);continue
   source=p.unbind(self.m.seed);slots=tuple(s for s in p.slots if s.key!=key)
   if slots:
    signal=sum(s.columns(self.m.width,self.m.seed)@values(source[s.key]) for s in slots)
    pages.append(Page(slots,signal.astype("<f8").tobytes()))
  pages=tuple(pages)
  digest=sha256(_directory(self.m.owner,self.m.predicates,self.m.width,self.m.seed,pages))
  for p in pages:digest.update(p.signal)
  forged=replace(self.m,pages=pages,generation=digest.hexdigest())
  seal=SealedMemory(forged);b=BatchBank(seal,self.body,self.places[0],"sense","agent","patient")
  self.assertEqual(b.score(self.cue,"scalar").status,"interference")
 def test_determinism(self):
  for method in ("scalar","robust","recurrent"):
   self.assertEqual(self.bank.score(self.cue,method),self.bank.score(self.cue,method))
if __name__=="__main__":unittest.main()
