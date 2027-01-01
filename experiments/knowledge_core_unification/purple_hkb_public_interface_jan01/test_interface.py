import unittest,json
from dataclasses import replace
from .interface import BodyInterface,Write,Revoke
from ..hkb.bound_world import HOME,world,report
from ..hkb.superposition import Memory,_probe
from ..hkb.hybrid_pages import HybridMemory
from ..hkb.budget_pages import BudgetMemory
from ..hkb.joint import factual
from ..hkb.lattice import Field
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route


def boot(kind,seed=18701,budget=None):
 w=world(seed,12,reserved=('duplicate',))
 if kind=='stock':m=Memory.acquire(w.body,('sense',),seed=seed)
 elif kind=='hybrid':m=HybridMemory.acquire(w.body,('sense',),seed=seed)
 else:
  m=BudgetMemory.acquire(w.body,('sense',),seed=seed,budget=20000,optimize='memory')
  if budget=='tight':m=BudgetMemory.acquire(w.body,('sense',),seed=seed,budget=m.allocation()['total'],optimize='memory')
 return w,BodyInterface(m,w.body)

def key(who):return (*HOME,'sense','agent',who,'patient')
def add(w):return tuple(Write(report('dup',g,'duplicate',w.states['held-0']),None) for g in ('red','blue'))

class Tests(unittest.TestCase):
 def test_all_codecs_source_and_geometry(self):
  for kind in ('stock','hybrid','budget'):
   w,b=boot(kind);q=_probe(key('held-0')).wire();x=b.read(q)
   self.assertEqual(x.factual['status'],'observed');self.assertEqual(x.geometry['status'],'recovered');self.assertTrue(x.geometry['levels']);self.assertTrue(x.geometry['relations'])
   self.assertFalse(json.loads(x.wire())['execution_permitted'])
   self.assertTrue(b.verify_read(x,q));self.assertFalse(b.verify_read(replace(x,request_sha='0'*64),q))
   y=b.write(add(w));self.assertEqual(y.status,'source_and_memory_current');self.assertNotEqual(y.generation,x.generation);self.assertEqual(len(y.operations),2);self.assertEqual(y.operations[0][0],'write');self.assertFalse(b.verify_read(x,q))
   z=b.read(_probe(key('duplicate')).wire());self.assertEqual(z.factual['status'],'observed');self.assertEqual(z.geometry['status'],'recovered')
   cue=factual(w.body,_probe(key('held-0'))).paired;routes=(Route(HOME,'sense','agent','patient',cue),)
   result=b.propose(routes,top_k=1);self.assertEqual(result.status,'ambiguous');self.assertIsNone(result.selected);self.assertFalse(json.loads(result.wire())['source_authority']);self.assertTrue(b.verify_proposal(result,routes,top_k=1));self.assertFalse(b.verify_proposal(replace(result,status='candidate_only'),routes,top_k=1))
   pins=z.factual['pins'];self.assertEqual(len(pins),2)
   # Use canonical receipt from active exact source, not a geometry result.
   from ..hkb.body import _receipt
   receipt=_receipt(w.body._active['dup.red'][0]);rev=b.write((Revoke(receipt),));self.assertEqual(rev.status,'source_and_memory_current')
   self.assertEqual(b.propose(routes,top_k=1).status,'candidate_only');self.assertFalse(b.verify_proposal(result,routes,top_k=1))
   last=b.read(q);self.assertEqual(last.geometry['levels'],x.geometry['levels']);self.assertEqual(last.geometry['relations'],x.geometry['relations'])
 def test_pending_budget(self):
  w,b=boot('budget',18703,'tight');old=b.read(_probe(key('held-0')).wire());r=b.write(add(w))
  self.assertEqual(r.status,'source_committed_memory_pending');self.assertIsNone(r.generation)
  self.assertFalse(b.gate.issued.current());new=b.read(_probe(key('duplicate')).wire())
  self.assertEqual(new.factual['status'],'observed');self.assertEqual(new.geometry['status'],'pending_memory');self.assertIsNone(new.generation)
  cue=factual(w.body,_probe(key('held-0'))).paired;routes=(Route(HOME,'sense','agent','patient',cue),)
  self.assertEqual(b.propose(routes).status,'pending_memory')
  with self.assertRaises(ValueError):b.write(add(w))
  resumed=b.resume();self.assertEqual(resumed.status,'source_committed_memory_pending');self.assertEqual(resumed.operations,r.operations);self.assertNotEqual(old.epoch,new.epoch)
 def test_no_proposal_as_source(self):
  w,b=boot('stock',18705);r=b.read(_probe(key('held-0')).wire())
  with self.assertRaises(ValueError):b.write((r,))
  self.assertEqual(b.read(_probe(key('held-0')).wire()).epoch,r.epoch)
 def test_invalid_multisource_transaction_rollback(self):
  w,b=boot('stock',18709);q=_probe(key('held-0')).wire();before=b.read(q)
  ops=add(w);wrong=Write(report('dup','blue','duplicate',w.states['held-0'],revision=2),0)
  with self.assertRaises((ValueError,TypeError)):b.write((ops[0],wrong))
  self.assertEqual(b.read(q),before);self.assertEqual(b.read(_probe(key('duplicate')).wire()).factual['status'],'unknown')
  self.assertEqual(b.write(ops).status,'source_and_memory_current')
 def test_unknown_budget_and_foreign(self):
  w=world(18707,24,reserved=('duplicate',));b=BodyInterface(Memory.acquire(w.body,('sense',),seed=18707),w.body);cue=factual(w.body,_probe(key('held-0'))).paired
  r=b.propose((Route(HOME,'sense','agent','patient',Field(())),));self.assertEqual(r.status,'unqualified')
  r=b.propose((Route(HOME,'sense','agent','patient',cue),),max_pages=1);self.assertEqual(r.status,'budget');self.assertIsNone(r.selected)
  with self.assertRaises(ValueError):w.body.write(report('dup','red','duplicate',w.states['held-0']))
  with self.assertRaises(ValueError):b.read(_probe(key('held-0')).wire())
