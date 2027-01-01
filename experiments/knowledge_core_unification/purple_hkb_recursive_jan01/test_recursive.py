import unittest
from dataclasses import replace
from hashlib import sha256
from world import create
from recursive import Session,Request,Layer
from prior_dag import Step
from experiments.knowledge_core_unification.hkb.superposition import Page,values,_directory
from experiments.knowledge_core_unification.hkb.sealed_read import SealedMemory
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.b,cls.s,cls.req,cls.truth,cls.labels,*_=create(58001,n=8)
 def pick(self,label):return self.req[self.labels.index(label)]
 def test_partial_context_role(self):
  q=self.pick('partial_context_role');r=Session(self.b,self.s).query((q,));o=r.outcomes[0];self.assertEqual(o.status,'candidate_only');self.assertEqual(o.proposal,self.truth[0]);self.assertEqual(len(o.excluded),7);self.assertEqual(len(o.completed),1);self.assertFalse(r.source_authority or r.execution_permitted)
 def test_flat_complete(self):
  x=Session(self.b,self.s);a=x.query(self.req);b=x.query(self.req,strategy='flat');self.assertEqual(a.semantic(),b.semantic());self.assertTrue(x.verify_current(a,self.req))
 def test_cue_table_references(self):
  from experiments.knowledge_core_unification.hkb.contract import decode,encode
  r=Session(self.b,self.s).query(self.req);p=decode(r.wire(),limit=16*1024*1024);used={c for row in p['outcomes'] for c in row['cue_certificates'] if c is not None};self.assertEqual(used,set(p['cue_table']))
  for row,o in zip(p['outcomes'],r.outcomes):
   from dataclasses import asdict
   self.assertEqual(encode([None if c is None else p['cue_table'][c] for c in row['cue_certificates']]),encode([None if c is None else asdict(c) for c in o.cue_certificates]))
 def test_unknown_weak_conflict_cycle_retained(self):
  x=Session(self.b,self.s)
  for label in ('control_missing','control_weak','control_conflict','control_cycle','control_bad','control_unknown'):
   o=x.query((self.pick(label),)).outcomes[0];self.assertEqual(o.status,'unresolved');self.assertTrue(o.unresolved);self.assertIsNone(o.proposal)
 def test_context_overlap(self):
  o=Session(self.b,self.s).query((self.pick('identical_context_geometry'),)).outcomes[0];self.assertEqual(o.status,'ambiguous');self.assertEqual(len(o.completed),2);self.assertIsNone(o.cue_certificates[1].winner)
 def test_multiple_start(self):
  o=Session(self.b,self.s).query((self.pick('multi_start'),)).outcomes[0];self.assertEqual(o.status,'ambiguous');self.assertEqual(len(o.completed),2)
 def test_exact_target(self):
  o=Session(self.b,self.s).query((self.pick('exact_endpoint_constraint'),)).outcomes[0];self.assertEqual(o.status,'candidate_only');self.assertEqual(len(o.excluded),1);self.assertEqual(o.excluded[0].reason[0][1],'explicit_target_mismatch')
 def test_budget_not_partial(self):
  x=Session(self.b,self.s)
  for caps in ({'max_paths':1},{'max_edges':1},{'max_probes':1},{'max_cues':1}):
   r=x.query((self.pick('partial_context_role'),),**caps);self.assertEqual(r.status,'budget');self.assertFalse(r.outcomes or r.edges or r.probes)
 def test_revoke_mid_session(self):
  b,s,req,truth,labels,pins,w,places,*_=create(58007,n=8);x=Session(b,s);prior=x.query((req[0],));done=[]
  def hook(i,p):
   if not done:done.append(True);b.revoke(pins[places[0],'b-0'][0])
  r=x.query((req[0],),hook=hook);self.assertEqual(r.status,'stale');self.assertFalse(r.outcomes);self.assertFalse(x.verify_current(prior,(req[0],)))
 def test_foreign(self):
  b,s,*_=create(58007,n=8);r=Session(self.b,s).query((self.req[0],));self.assertEqual(r.status,'foreign')
 def test_rehashed_missing_slot(self):
  m=self.s.memory;key=next(k for p in m.pages for z in p.slots for k in (z.key,) if k[3]=='b' and k[4]=='agent' and k[5].endswith('mid-0'))
  pages=[]
  for p in m.pages:
   if not any(z.key==key for z in p.slots):pages.append(p);continue
   source=p.unbind(m.seed);slots=tuple(z for z in p.slots if z.key!=key)
   if slots:
    signal=sum(z.columns(m.width,m.seed)@values(source[z.key]) for z in slots);pages.append(Page(slots,signal.astype('<f8').tobytes()))
  pages=tuple(pages);digest=sha256(_directory(m.owner,m.predicates,m.width,m.seed,pages))
  for p in pages:digest.update(p.signal)
  forged=replace(m,pages=pages,generation=digest.hexdigest());r=Session(self.b,SealedMemory(forged)).query((self.req[0],));self.assertEqual(r.status,'interference');self.assertFalse(r.outcomes)
if __name__=='__main__':unittest.main()
