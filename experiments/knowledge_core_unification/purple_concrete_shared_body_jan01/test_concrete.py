import unittest,struct,json
from ..hkb.contract import encode,decode
from ..hkb.bound_world import read_packet
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..hkb.lattice import Field
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from ..purple_integer_issued_query_jan01.query import Request
from ..purple_shared_basis_jan01.codec import Policy,key as tkey
from ..purple_shared_basis_jan01.adversarial import fixture
from ..purple_compact_relational_cue_jan01.world import write_packet
from ..purple_hkb_delta_issuance_jan01.issuance import Write
from .body import ConcreteBody
from .checkpoint import export,restore,h
from .receiver import Blue,Yellow,Receiver,state_pin
from .pending_panel import feasible,impossible
class Tests(unittest.TestCase):
    def make(self,mode='integer',seed=24401):
        b,f,p,r=make(seed,24,'correlated',12);a=ConcreteBody.open(b,Policy(('sense',),seed,'geo'if mode=='integer'else'flat',True,lattice_bits=40),1<<20);w=list(f)[2]
        return a,f,p,r,Request((Route(p[w],'sense','agent','patient',f[w]),),top_k=1),read_packet(w,place=p[w])
    def test_exact_checkpoint_both(self):
        for mode in ('flat','integer'):
            a,f,p,r,q,pkt=self.make(mode);raw=export(a);z=restore(raw,h(raw));self.assertEqual(z.state(),a.state());self.assertEqual(export(z),raw);self.assertEqual(a.gate.issued.memory.wire(),z.gate.issued.memory.wire())
            self.assertEqual(a.propose_batch((q,)).frames[0].wire(),z.propose_batch((q,)).frames[0].wire());self.assertEqual(a.read(pkt).wire(),z.read(pkt).wire())
    def test_untrusted_sha_refusal(self):
        a,*_=self.make();raw=export(a)
        with self.assertRaises(ValueError):restore(raw,'0'*64)
        with self.assertRaises(ValueError):restore(raw+b'x',h(raw))
    def test_forged_source_root_refusal(self):
        a,*_=self.make();raw=export(a);hl,sl,ml=struct.unpack('<III',raw[:12]);header=decode(raw[12:12+hl],1<<20);header['source_root']=header['old_source']='0'*64;hr=encode(header);bad=struct.pack('<III',len(hr),sl,ml)+hr+raw[12+hl:]
        with self.assertRaises(ValueError):restore(bad,h(bad))
    def test_forged_numeric_payload_refusal(self):
        a,*_=self.make();raw=export(a);hl,sl,ml=struct.unpack('<III',raw[:12]);header=decode(raw[12:12+hl],1<<20);m=bytearray(raw[-ml:]);m[-80]^=1;header['m_sha']=h(bytes(m));hr=encode(header);bad=struct.pack('<III',len(hr),sl,ml)+hr+raw[12+hl:12+hl+sl]+bytes(m)
        with self.assertRaises((ValueError,UnicodeDecodeError)):restore(bad,h(bad))
    def test_receiver_channel_and_replay(self):
        a,f,p,r,q,pkt=self.make();y=Yellow(a.owner._owner.namespace);b=Blue(a.owner._owner.namespace);pr=a.propose_batch((q,)).frames[0];rr=a.read(pkt);pin=state_pin(a)
        x=y.receive(a,pr.wire(),q,expected_state=pin);z=y.receive(a,pr.wire(),q,expected_state=pin);self.assertTrue(x.verified);self.assertTrue(z.replay);self.assertEqual(x.receipt_sha,z.receipt_sha)
        self.assertTrue(b.receive(a,rr.wire(),pkt,expected_state=pin).verified);self.assertFalse(y.receive(a,rr.wire(),q,expected_state=pin).verified);self.assertFalse(b.receive(a,pr.wire(),pkt,expected_state=pin).verified)
        tamper=decode(pr.wire(),4<<20);tamper['execution_permitted']=True;self.assertFalse(y.receive(a,encode(tamper),q,expected_state=pin).verified)
        self.assertFalse(x.execution_permitted or x.source_authority or x.proposal_authority)
    def test_rollback_after_source_only(self):
        a,f,p,r,q,pkt=self.make();raw=export(a);old=a.propose_batch((q,)).frames[0];y=Yellow(a.owner._owner.namespace);self.assertTrue(y.receive(a,old.wire(),q,expected_state=state_pin(a)).verified)
        a.write(operations(f,p,r)[1][1]);now=a.propose_batch((q,)).frames[0];self.assertTrue(y.receive(a,now.wire(),q,expected_state=state_pin(a)).verified)
        z=restore(raw,h(raw));self.assertEqual(y.receive(z,old.wire(),q,expected_state=state_pin(z)).status,'source_rollback_or_fork')
    def test_same_root_epoch_journal_fork(self):
        a,f,p,r,q,pkt=self.make(seed=24403);b,_,_,_,_,_=self.make(seed=24403);ids=list(f);w=ids[3]
        a.write((Write(write_packet('spare','red',f[w],p[w]),None),));b.write((Write(write_packet('spare','red',f[ids[4]],p[w]),None),))
        self.assertEqual(a.state(),b.state());self.assertNotEqual(a.journal_pin(),b.journal_pin());self.assertNotEqual(state_pin(a),state_pin(b))
        y=Yellow(a.owner._owner.namespace);x=a.propose_batch((q,)).frames[0];z=b.propose_batch((q,)).frames[0];self.assertTrue(y.receive(a,x.wire(),q,expected_state=state_pin(a)).verified)
        self.assertEqual(y.receive(b,z.wire(),q,expected_state=state_pin(b)).status,'source_rollback_or_fork')
    def test_receiver_restart_floor(self):
        a,f,p,r,q,pkt=self.make(seed=24409);y=Yellow(a.owner._owner.namespace);raw=export(a);old=a.propose_batch((q,)).frames[0];self.assertTrue(y.receive(a,old.wire(),q,expected_state=state_pin(a)).verified);old_receiver=y.checkpoint()
        a.write(operations(f,p,r)[1][1]);now=a.propose_batch((q,)).frames[0];self.assertTrue(y.receive(a,now.wire(),q,expected_state=state_pin(a)).verified)
        wire=y.checkpoint();new=Receiver.restore(wire,h(wire),minimum_epoch=a.state()['epoch']);self.assertTrue(new.receive(a,now.wire(),q,expected_state=state_pin(a)).replay)
        z=restore(raw,h(raw));self.assertEqual(new.receive(z,old.wire(),q,expected_state=state_pin(z)).status,'source_rollback_or_fork')
        with self.assertRaises(ValueError):Receiver.restore(old_receiver,h(old_receiver),minimum_epoch=a.state()['epoch'])
    def test_source_revision_rollback(self):
        a,f,p,r,q,pkt=self.make();before=export(a);w=list(f)[2]
        with self.assertRaises(ValueError):a.write((Write(write_packet(w,'red',f[w],p[w],4),0),))
        self.assertEqual(export(a),before)
    def test_last_anchor_checkpoint(self):
        for mode in ('flat','integer'):
            b,f,p,r=fixture(24405);a=ConcreteBody.open(b,Policy(('sense',),24405,'geo'if mode=='integer'else'flat',True,lattice_bits=40),1<<20);ids=list(f);rare=tkey((.75,.15,.10));self.assertIn(rare,{tkey(q)for _,q in a.gate.issued.memory.templates})
            raw=export(a);y=Blue(a.owner._owner.namespace);pkt=read_packet(ids[2],place=p[ids[2]]);old=a.read(pkt);self.assertTrue(y.receive(a,old.wire(),pkt,expected_state=state_pin(a)).verified)
            for i in (0,8,16):
                w=ids[i];v=Field(tuple((j,l,(.13,.37,.50))if j==0 else(j,l,q)for j,l,q in f[w].rows));self.assertEqual(a.write(tuple(Write(write_packet(w,z,v,p[w],1),0)for z in ('red','blue'))).status,'source_and_memory_current')
            self.assertNotIn(rare,{tkey(q)for _,q in a.gate.issued.memory.templates});self.assertGreaterEqual(a.gate.issued.metrics['rebased'],2)
            raw2=export(a);z=restore(raw2,h(raw2));self.assertEqual(z.gate.issued.memory.wire(),a.gate.issued.memory.wire());self.assertNotIn(rare,{tkey(q)for _,q in z.gate.issued.memory.templates})
            now=z.read(pkt);self.assertTrue(y.receive(z,now.wire(),pkt,expected_state=state_pin(z)).verified)
            oldbody=restore(raw,h(raw));self.assertFalse(y.receive(oldbody,old.wire(),pkt,expected_state=state_pin(oldbody)).verified)
    def test_pending_checkpoint_reissue(self):
        for mode in ('flat','integer'):
            x=feasible(mode,24351);self.assertTrue(x['plan']['feasible']);self.assertLessEqual(x['allocation']['combined'],x['plan']['cap'])
    def test_pending_checkpoint_impossible(self):
        for mode in ('flat','integer'):
            x=impossible(mode,24358);self.assertGreater(x['source_lower_bound'],x['cap']);self.assertEqual(x['state']['status'],'pending')
if __name__=='__main__':unittest.main()
