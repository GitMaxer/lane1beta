import unittest,struct
from dataclasses import replace
from ..hkb.contract import encode,decode
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_shared_basis_jan01.codec import Policy
from ..purple_concrete_shared_body_jan01.receiver import Yellow as OldYellow
from ..purple_integer_issued_query_jan01.query import Request
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from ..purple_hkb_delta_issuance_jan01.issuance import Write
from ..purple_hkb_fast_tape_jan01.fixture import ops
from .body import Body
from .checkpoint import export,restore,h,transition_wire
from .receiver import Yellow,state_pin
from .pending_panel import setup,feasible,impossible
from .anchor_panel import run as anchor
from .tape_panel import setup as tape_setup,compare_tape,run as tape_run
from .benchmark import run
class PersistentSharedTests(unittest.TestCase):
 def test_attachment_retires_mutable_atlas(self):
  owner,*_=make(24801,12,'correlated',6);old=owner._atlas;a=Body.open(owner,Policy(('sense',),24801,'flat',True,lattice_bits=40),1<<20)
  self.assertIsNot(old,owner._atlas);self.assertFalse(old._active);self.assertTrue(a.closure.current())
 def test_actual_common_controls(self):
  x=run(24803,12,'correlated',6);self.assertEqual(len(x['phases']),9)
 def test_epoch_and_transition(self):
  a,f,p,r=setup('flat',24805);g=a.gate;before=a.state();old=g.issued
  op=next(o for n,o in operations(f,p,r)if n=='weak_witness');a.write(op);d=g.transition;self.assertTrue(d.current()and a.closure.current());self.assertNotEqual(before['atlas_root'],a.state()['atlas_root']);self.assertGreater(a.state()['epoch'],before['epoch']);self.assertFalse(old.current())
  op=next(o for n,o in operations(f,p,r)if n=='qualify_spare');a.write(op);self.assertFalse(d.current())
 def test_forged_closure(self):
  a,f,p,r=setup('flat',24807);g=a.gate;op=operations(f,p,r)[0][1];d=g.commit(g.prepare(g.issued,op));real=g.transition;g.transition=replace(real,events=());self.assertTrue(g.transition.current());self.assertEqual(a.closure.consume()['status'],'stale');g.transition=real;a.closure.rebuild();self.assertTrue(a.closure.current());g.issue(g.build_candidate(d),d);self.assertTrue(g.issued.current())
 def test_checkpoint_atlas_forgery(self):
  a,*_=setup('flat',24809);raw=export(a);hl,sl,ml=struct.unpack('<III',raw[:12]);x=decode(raw[12:12+hl],1<<20);x['atlas_root']=x['old_atlas']='0'*64;hd=encode(x);z=struct.pack('<III',len(hd),sl,ml)+hd+raw[12+hl:];
  with self.assertRaises(ValueError):restore(z,h(z))
 def test_receiver_class_boundary(self):
  a,f,p,r=setup('flat',24811);w=list(f)[0];q=Request((Route(p[w],'sense','agent','patient',f[w]),),top_k=1);frame=a.propose_batch((q,)).frames[0];y=Yellow(a.owner._owner.namespace);self.assertTrue(y.receive(a,frame.wire(),q,expected_state=state_pin(a)).verified);old=OldYellow(a.owner._owner.namespace);self.assertFalse(old.receive(a,frame.wire(),q,expected_state=state_pin(a)).verified)
  raw=export(a);z=restore(raw,h(raw));self.assertTrue(y.receive(z,frame.wire(),q,expected_state=state_pin(z)).verified)
 def test_incompatible_tape_schema(self):
  owner,*_=make(24813,12,'correlated',6);a=Body.open(owner,Policy(('sense',),24813,'flat',True,lattice_bits=40),1<<20,tape=True);self.assertIsNone(a.tape);self.assertEqual(a.last_tape['status'],'incompatible_schema');self.assertTrue(a.gate.guard.current())
 def test_pending_flat_cap(self):self.assertTrue(feasible('flat',24651)['plan']['feasible'])
 def test_impossible_integer_cap(self):
  z=impossible('integer',24658);self.assertGreater(z['source_lower_bound'],z['cap'])
 def test_last_anchor(self):self.assertGreater(len(anchor('integer')['rows']),2)
 def test_tape_same_owner(self):
  x=tape_run(24815,'flat');self.assertTrue(x['missed']['stale']);self.assertEqual(len(x['rows']),7)
 def test_pending_tape(self):
  w,a=tape_setup(24817,'flat',fit=3,cal=2);b=a.owner.dumps();cap=a.gate.allocation()['combined'];owner=type(a.owner).loads(b);z=Body.open(owner,a.gate.policy,cap,tape=True,share_metadata=True);batch=tuple(ops([w.fit[3]]));x=z.write(batch);self.assertEqual(x.status,'source_committed_memory_pending');self.assertTrue(z.tape.status().tape_current);self.assertFalse(z.tape.status().law_ready);n=z.owner.dumps();raw=export(z);j=restore(raw,h(raw));self.assertEqual(j.owner.dumps(),n);self.assertEqual(transition_wire(z.gate.transition),transition_wire(j.gate.transition));self.assertTrue(j.tape.status().tape_current);self.assertFalse(j.tape.status().law_ready);compare_tape(j)
