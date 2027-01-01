import unittest,copy
from dataclasses import replace
from hashlib import sha256
from .checkpoint import capture,restore,digest,decode,encode
from ..purple_hkb_public_interface_jan01.test_interface import boot,key,add
from ..purple_hkb_public_interface_jan01.interface import Write,Revoke
from ..purple_hkb_public_interface_jan01.migration import Migrator
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from ..hkb.bound_world import HOME,report
from ..hkb.body import _receipt
from ..hkb.joint import factual
from ..hkb.superposition import _probe,_directory
from ..purple_hkb_complete_issuance_jan01.complete import _blocks

class Tests(unittest.TestCase):
 def test_exact_live_acquire_revise_revoke_all_codecs(self):
  for i,typ in enumerate(('stock','hybrid','budget')):
   w,b=boot(typ,20001+i*6);q=_probe(key('held-0')).wire();old=b.read(q)
   b.write(add(w));r=b.write((Revoke(_receipt(w.body._active['dup.red'][0])),));self.assertEqual(r.status,'source_and_memory_current')
   cue=factual(w.body,_probe(key('held-0'))).paired;routes=(Route(HOME,'sense','agent','patient',cue),)
   before=b.propose(routes);cp=capture(b);c=restore(cp.raw,expected_sha256=cp.sha256)
   self.assertEqual(c._state(),b._state());self.assertEqual(c.owner.dumps(),w.body.dumps());self.assertEqual(capture(c).raw,cp.raw)
   self.assertEqual(c.read(q),b.read(q));self.assertEqual(c.propose(routes),before);self.assertEqual(c.read(q).factual,old.factual)
   self.assertEqual(tuple(p.signal for p in _blocks(c.gate.issued.memory)),tuple(p.signal for p in _blocks(b.gate.issued.memory)))
   self.assertFalse(c.verify_read(old,q));rev=Write(report('obs-held-0','red','held-0',w.states['held-0'],revision=1),0)
   self.assertEqual(b.write((rev,)),c.write((rev,)));self.assertEqual(capture(b).raw,capture(c).raw)
 def test_pending_crash_after_authoritative_source_commit(self):
  w,b=boot('budget',20021,'tight');q=_probe(key('held-0')).wire();old=b.read(q);ops=add(w);p=b.write(ops);self.assertEqual(p.status,'source_committed_memory_pending')
  with self.assertRaises(ValueError):capture(b)
  cp=capture(b,pending_operations=ops);c=restore(cp.raw,expected_sha256=cp.sha256)
  self.assertEqual(c._state(),b._state());self.assertFalse(c.gate.issued.current());self.assertEqual(c.read(_probe(key('duplicate')).wire()),b.read(_probe(key('duplicate')).wire()));self.assertFalse(c.verify_read(old,q))
  self.assertEqual(c.resume(),b.resume());self.assertEqual(capture(c,pending_operations=ops).raw,cp.raw)
  for x in (b,c):
   m=Migrator(x);m.commit(m.prepare('budget',budget=20000))
   x.write((Revoke(_receipt(x.owner._active['dup.red'][0])),))
  self.assertEqual(capture(b).raw,capture(c).raw);self.assertEqual(c.read(q).factual,old.factual)
 def test_pending_replay_noop_and_noncanonical_packet(self):
  w,b=boot('budget',20023,'tight');a=add(w);p=Write(b' '+a[0].packet+b' ',a[0].expected_prior);ops=(p,Write(p.packet,0),a[1]);r=b.write(ops);self.assertEqual(r.status,'source_committed_memory_pending')
  cp=capture(b,pending_operations=ops);c=restore(cp.raw,expected_sha256=cp.sha256);self.assertEqual(c.resume(),b.resume());self.assertEqual(capture(c,pending_operations=ops).raw,cp.raw)
 def test_rehashed_omitted_page_self_consistent_generation_rejected(self):
  w,b=boot('stock',20031);cp=capture(b);x=decode(cp.raw,64<<20);m=b.gate.issued.memory;pages=m.pages[:-1]
  h=sha256(_directory(m.owner,m.predicates,m.width,m.seed,pages))
  for p in pages:h.update(p.signal)
  g=h.hexdigest();x['generation']=x['prior']['generation']=g;x['prior']['pages'].pop();raw=encode(x)
  with self.assertRaises(ValueError):restore(raw,expected_sha256=digest(raw))
 def test_trusted_external_pin_prevents_rollback_and_tamper(self):
  w,b=boot('hybrid',20035);old=capture(b);b.write(add(w));new=capture(b)
  with self.assertRaises(ValueError):restore(old.raw,expected_sha256=new.sha256)
  with self.assertRaises(ValueError):restore(new.raw+b' ',expected_sha256=new.sha256)
  x=decode(new.raw,64<<20);x['prior']['pages'][0]['signal']='A'+x['prior']['pages'][0]['signal'][1:];raw=encode(x)
  if raw!=new.raw:
   with self.assertRaises(ValueError):restore(raw,expected_sha256=digest(raw))
 def test_prepared_plan_checkpoint_refused(self):
  w,b=boot('stock',20037);p=b.gate.prepare(b.gate.issued,add(w))
  with self.assertRaises(ValueError):capture(b)
  b.gate.cancel(p);self.assertEqual(capture(b).epoch,b.owner._atlas.epoch)
 def test_source_graph_only_epoch_preserved(self):
  w,b=boot('stock',20039);cp=capture(b);old=b._state();b.write((add(w)[0],));self.assertEqual(old[1:],b._state()[1:]);self.assertGreater(b._state()[0],old[0]);c=capture(b)
  self.assertNotEqual(cp.sha256,c.sha256);self.assertEqual(restore(c.raw,expected_sha256=c.sha256)._state(),b._state())
 def test_pending_tampered_receipt_refused_even_rehashed(self):
  w,b=boot('budget',20041,'tight');ops=add(w);b.write(ops);x=decode(capture(b,pending_operations=ops).raw,64<<20);x['pending']['proofs'][0][4]='0'*64;raw=encode(x)
  with self.assertRaises(ValueError):restore(raw,expected_sha256=digest(raw))
