import unittest
from dataclasses import replace
from hashlib import sha256
from unittest.mock import patch
import numpy as np
from ..hkb.bound_world import world,record,report,read_packet,HOME
from ..hkb.superposition import Memory,_probe
from ..hkb.joint import factual
from ..hkb.lattice import Field
from ..hkb.compact_hybrid import CompactPage,_wire,_coordinate,_pack,RAW
from ..hkb.compact_batch import FactorCache
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Revoke
from ..purple_hkb_delta_issuance_jan01.directory import records
from ..purple_hkb_complete_issuance_jan01.complete import TYPES,_same_field
from ..purple_hkb_public_interface_jan01.interface import BodyInterface
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from .carrier import CompactM,CodecPolicy
from .gate import CompactGate

def fixture(seed):
    w=world(seed,12,reserved=('duplicate','spare'));record(w.body,'dup','duplicate',w.states['held-0'])
    return w
class Tests(unittest.TestCase):
    def setUp(self):
        self.w=fixture(21801);self.policy=CodecPolicy(('sense',),21801)
        self.g=CompactGate(self.w.body,self.policy,500000)
        self.key=(*HOME,'sense','agent','duplicate','patient')
        cue=factual(self.w.body,_probe((*HOME,'sense','agent','held-0','patient'))).paired
        self.routes=(Route(HOME,'sense','agent','patient',cue),)
    def ops(self,who='held-1'):
        return tuple(Write(report('obs-'+who,g,who,self.w.states['held-2'],revision=1),0)for g in ('red','blue'))
    def pending(self,ops):
        return self.g.commit(self.g.prepare(self.g.issued,ops))
    def test_explicit_sole_carrier_no_raw_memory_or_types_patch(self):
        w=fixture(21803)
        with patch.object(Memory,'acquire',side_effect=AssertionError('raw M construction')):
            g=CompactGate(w.body,CodecPolicy(('sense',),21803),500000)
            self.assertTrue(g.issued.current());self.assertIsInstance(g.issued.memory,CompactM)
            self.assertNotIn(CompactM,TYPES)
            self.assertTrue(all(type(p)is CompactPage for p in g.issued.pages))
            self.assertEqual(g.read(read_packet('duplicate')).geometry['status'],'recovered')
    def test_semantics_and_raw_reference(self):
        w=fixture(21801);raw=BodyInterface(Memory.acquire(w.body,('sense',),seed=21801),w.body)
        a=self.g.propose(self.routes,top_k=16);b=raw.propose(self.routes,top_k=16)
        self.assertEqual(a.status,b.status);self.assertEqual(a.status,'ambiguous')
        self.assertEqual({q['address']for q in a.routes[0]['hits']},{q['address']for q in b.routes[0]['hits']})
        self.assertEqual(a.source_directory,b.source_directory);self.assertNotEqual(a.generation,b.generation);self.assertNotEqual(a.request_sha,b.request_sha)
        self.assertFalse(a.source_authority);self.assertFalse(a.execution_permitted)
        for q in a.routes[0]['hits']:
            z=next(r for r in b.routes[0]['hits']if r['address']==q['address']);self.assertAlmostEqual(q['distance'],z['distance'],places=8)
            self.assertEqual(q['pins'],z['pins'])
    def test_omitted_and_suppressed_competitor(self):
        delta=self.pending(self.ops());good=self.g.build_candidate(delta);self.assertFalse(self.g.issued.current())
        pages=[]
        for p in good.pages:
            if not any(s.key==self.key for s in p.slots):pages.append(p);continue
            ss=tuple(s for s in p.slots if s.key!=self.key)
            if ss:pages.append(CompactPage.capture(p.owner,ss,p.width,p.seed,p.geo))
        omitted=CompactM.assemble(good.owner,good.policy,good.epoch,tuple(pages))
        self.assertTrue(omitted.content_current())
        with self.assertRaisesRegex(ValueError,'incomplete source inventory'):self.g.issue(omitted,delta)
        pages=[]
        for p in good.pages:
            if not any(s.key==self.key for s in p.slots):pages.append(p);continue
            fields={s.key:factual(p.owner,_probe(s.key)).paired for s in p.slots}
            fields[self.key]=Field(tuple((i,(l+1)%64,(0.,0.,1.))for i,l,w in fields[self.key].rows))
            ords,x=_coordinate(p.slots,p.width,p.seed,p.geo,fields);prefix=np.packbits(((ords[:,None]>>np.arange(6))&1).astype(np.uint8).ravel(),bitorder='little').tobytes();payload=prefix+_pack(x,RAW,1.)
            seal=sha256(_wire(p.owner,p.slots,p.width,p.seed,p.geo,RAW,payload)).hexdigest();forged=replace(p,mode=RAW,payload=payload,seal=seal);object.__setattr__(forged,'_validated',seal);pages.append(forged)
        suppressed=CompactM.assemble(good.owner,good.policy,good.epoch,tuple(pages))
        with self.assertRaisesRegex(ValueError,'suppressed or replaced'):self.g.issue(suppressed,delta)
        self.assertIs(self.g.pending,delta);self.g.issue(good,delta);self.assertTrue(self.g.issued.current())
    def test_malformed_codec_and_policy_rejected(self):
        delta=self.pending(self.ops());good=self.g.build_candidate(delta);p=good.pages[0]
        bad=replace(p,mode=255);forged=replace(good,pages=(bad,)+good.pages[1:])
        self.assertFalse(forged.content_current())
        with self.assertRaises(ValueError):self.g.issue(forged,delta)
        payload=p.payload[:-1];seal=sha256(_wire(p.owner,p.slots,p.width,p.seed,p.geo,p.mode,payload)).hexdigest()
        truncated=replace(p,payload=payload,seal=seal);object.__setattr__(truncated,'_validated',seal)
        forged=CompactM.assemble(good.owner,good.policy,good.epoch,(truncated,)+good.pages[1:])
        with self.assertRaises(ValueError):self.g.issue(forged,delta)
        foreign=replace(good,policy=CodecPolicy(('sense',),21801,'flat','direct'))
        with self.assertRaises(ValueError):self.g.issue(foreign,delta)
        self.g.issue(good,delta)
    def test_epoch_digest_request_separation_and_exact_replay(self):
        old=self.g.issued;read=self.g.read(read_packet('duplicate'));proposal=self.g.propose(self.routes)
        result=self.g.write((Write(report('obs-spare','red','spare',self.w.states['held-0']),None),))
        self.assertEqual(result.status,'source_and_memory_current');new=self.g.issued
        self.assertEqual(new.generation,old.generation);self.assertEqual(new.source_seal,old.source_seal);self.assertGreater(new.epoch,old.epoch)
        self.assertFalse(old.current());self.assertFalse(self.g.verify_read(read,read_packet('duplicate')));self.assertFalse(self.g.verify_proposal(proposal,self.routes))
        newread=self.g.read(read_packet('duplicate'));self.assertEqual(newread.request_sha,read.request_sha);self.assertNotEqual(newread.epoch,read.epoch)
        receipt=self.w.receipts['held-0'][0];raw=self.w.body._atlas._sources[receipt[0]].record.raw
        again=self.g.write((Write(raw,receipt[1]),));self.assertEqual(again.status,'source_and_memory_current')
        self.assertFalse(new.current());self.assertEqual(self.g.issued.epoch,new.epoch);self.assertEqual(self.g.issued.generation,new.generation)
    def test_initial_budget_failure_does_not_install_guard(self):
        w=fixture(21805);old=w.body._active
        with self.assertRaises(ValueError):CompactGate(w.body,CodecPolicy(('sense',),21805),1)
        self.assertIs(w.body._active,old)
        record(w.body,'new-spare','spare',w.states['held-0'])
        self.assertTrue(CompactGate(w.body,CodecPolicy(('sense',),21805),500000).issued.current())
    def test_original_combined_cap_pending_and_reissue(self):
        self.g.combined_budget=self.g.allocation()['combined'];cap=self.g.combined_budget;old=self.g.issued
        r=self.g.write((Write(report('obs-spare','red','spare',self.w.states['held-0']),None),))
        self.assertEqual(r.status,'source_committed_memory_pending');self.assertEqual(self.g.combined_budget,cap);self.assertFalse(old.current())
        self.assertEqual(self.g.read(read_packet('duplicate')).geometry['status'],'pending_memory')
        self.assertEqual(self.g.propose(self.routes).status,'pending_memory')
        self.assertEqual(self.g.pending.source_seal,old.source_seal)
        self.assertEqual(self.g.resume(budget=cap+4096).status,'source_and_memory_current')
        self.assertEqual(self.g.issued.generation,old.generation);self.assertTrue(self.g.issued.current())
    def test_partial_transaction_rollback_and_old_rehash_refusal(self):
        old=self.g.issued;before=self.w.body.dumps();a,b=self.ops()
        with self.assertRaises(ValueError):self.pending((a,replace(b,expected_prior=99)))
        self.assertTrue(old.current());self.assertEqual(self.w.body.dumps(),before)
        delta=self.pending(self.ops());candidate=self.g.build_candidate(delta)
        p=old.pages[0];payload=bytes([p.payload[0]^1])+p.payload[1:];seal=sha256(_wire(p.owner,p.slots,p.width,p.seed,p.geo,p.mode,payload)).hexdigest()
        object.__setattr__(p,'payload',payload);object.__setattr__(p,'seal',seal);object.__setattr__(p,'_validated',seal)
        with self.assertRaises(ValueError):self.g.issue(candidate,delta)
        self.assertIs(self.g.pending,delta)
    def test_atlas_corruption_bootstrap_and_pending(self):
        w=fixture(21807)
        from ..hkb.body import _id
        event=('event',_id('lab','dup'));w.body._atlas._index[event]=w.body._atlas._index[event][:1]
        with self.assertRaises(ValueError):CompactGate(w.body,CodecPolicy(('sense',),21807),500000)
        delta=self.pending(self.ops());self.w.body._atlas._index=dict(self.w.body._atlas._index)
        with self.assertRaises(ValueError):self.g.build_candidate(delta)
        self.assertFalse(self.g.issued.current())
    def test_factor_pin_changed_value_and_mask(self):
        old=self.g.issued;cache=FactorCache(8<<20);k=(*HOME,'sense','agent','held-1','patient')
        before=old.read_batch((k,),cache)[0][1]
        self.assertEqual(self.g.write(self.ops()).status,'source_and_memory_current')
        new=self.g.issued;after=new.read_batch((k,),cache)[0][1];self.assertNotEqual(before,after);self.assertFalse(old.current())
        self.assertTrue(_same_field(after,factual(self.w.body,_probe(k)).paired))
        state=dict(self.w.states['held-2']);extra=next(i for i in range(64)if i not in state);state[extra]=(.2,.3,.5);miss=cache.stats['misses']
        self.g.write(tuple(Write(report('obs-held-1',gr,'held-1',state,revision=2),1)for gr in ('red','blue')))
        found=self.g.issued.read_batch((k,),cache)[0][1];self.assertGreater(cache.stats['misses'],miss);self.assertTrue(_same_field(found,factual(self.w.body,_probe(k)).paired))
    def test_small_context_cache_exact_and_bounded(self):
        w=fixture(21811);policy=CodecPolicy(('sense',),21811,'compact','context',200000,1<<20,128<<10)
        g=CompactGate(w.body,policy,500000);m=g.issued.memory
        self.assertTrue(g.issued.current());self.assertLessEqual(m._layout_cache.column_bytes,1<<20)
        self.assertLessEqual(m._layout_cache.decision_bytes,128<<10)
        self.assertEqual(g.read(read_packet('duplicate')).geometry['status'],'recovered')
        self.assertTrue(all(len({s.key[1]for s in p.slots})==1 for p in m.pages))
        self.assertEqual(g.write(tuple(Revoke(r)for r in w.receipts['held-1'])).status,'source_and_memory_current')
        self.assertTrue(g.issued.current())
    def test_strong_flat_under_same_issuance(self):
        w=fixture(21809);g=CompactGate(w.body,CodecPolicy(('sense',),21809,'flat','direct'),500000)
        self.assertTrue(g.issued.current());self.assertTrue(all(p.geo=='flat'for p in g.issued.pages))
        self.assertEqual(g.read(read_packet('duplicate')).geometry['status'],'recovered')
        self.assertEqual(g.write(tuple(Revoke(r)for r in w.receipts['held-1'])).status,'source_and_memory_current')
        self.assertNotIn((*HOME,'sense','agent','held-1','patient'),records(g.issued.root))
if __name__=='__main__':unittest.main()
