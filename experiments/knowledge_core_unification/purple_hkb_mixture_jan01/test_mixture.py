"""Independent contract checks; no held worlds or calibration labels consulted."""
import unittest
from hashlib import sha256
from dataclasses import replace
from experiments.knowledge_core_unification.hkb.superposition import Page,values,_directory,_probe
from experiments.knowledge_core_unification.hkb.sealed_read import SealedMemory
from uncertainty import BatchBank
from panel import make
from mixture import flat,features
from run import arrays,selection
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.owner,cls.seal,cls.banks,cls.cases,cls.places=make('train',57001)
 def cue(self,label):return next(x for x in self.cases if x[2]==label)
 def feat(self,label):
  p,r,_,q,t=self.cue(label);b=self.banks[p,r];rival=self.banks[self.places[1-self.places.index(p)],r];_,support=flat(self.owner,p,r)
  return features(q,b.storage,rival.storage,support)
 def test_exact_duplicate(self):self.assertLessEqual(self.feat('exact_duplicate')['margin'],1e-8)
 def test_weak_mix_relative(self):
  f=self.feat('mixed_weak');self.assertGreater(f['rel'],.3);self.assertIsNotNone(f['rel_pair'])
 def test_cross_context(self):self.assertLessEqual(self.feat('context_overlap')['ctx_gap'],1e-8)
 def test_source_field_completeness(self):
  for (p,r),b in self.banks.items():
   self.assertEqual(b.status,'ready');self.assertEqual(set(b.storage),set(flat(self.owner,p,r)[0]))
 def test_sparse_source_count(self):
  p,r,_,q,t=self.cue('sparse_source');self.assertLess(len(q.rows),8);f=self.feat('sparse_source');self.assertGreaterEqual(f['support'],2)
 def test_forged_omission(self):
  m=self.seal.memory;p=self.places[0];key=next(k for k in self.banks[p,'agent'].storage if k[5].endswith('duplicate'));pages=[]
  for page in m.pages:
   if not any(s.key==key for s in page.slots):pages.append(page);continue
   source=page.unbind(m.seed);slots=tuple(s for s in page.slots if s.key!=key)
   if slots:
    signal=sum(s.columns(m.width,m.seed)@values(source[s.key]) for s in slots);pages.append(Page(slots,signal.astype('<f8').tobytes()))
  pages=tuple(pages);digest=sha256(_directory(m.owner,m.predicates,m.width,m.seed,pages))
  for page in pages:digest.update(page.signal)
  forged=replace(m,pages=pages,generation=digest.hexdigest());bad=BatchBank(SealedMemory(forged),self.owner,p,'sense','agent','patient');self.assertEqual(bad.status,'interference')
 def test_foreign_stale(self):
  owner,s,banks,cases,places=make('train',57011);p=places[0];b=banks[p,'agent'];q=_probe(next(iter(b.storage)));fr=owner.read(q.wire());self.assertEqual(BatchBank(s,self.owner,p,'sense','agent','patient').status,'foreign');owner.revoke(fr.pins[0]);self.assertEqual(b._live(),'stale')
 def test_disabled_no_accept(self):
  f=self.feat('clean_noise');a=arrays([dict(seed=1,hkb=f,truth=f['best'])],'scalar');self.assertFalse(selection(a,{'enabled':False}).any())
if __name__=='__main__':unittest.main()
