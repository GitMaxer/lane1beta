import unittest
import numpy as np
from ..hkb.bound_world import report
from ..hkb.hybrid_benchmark import key
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..hkb.compact_hybrid import CompactPage,RAW,FIXED
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Revoke
from ..purple_hkb_delta_issuance_jan01.directory import seal
from ..purple_compact_sole_jan01.carrier import CodecPolicy,CompactM
from ..purple_compact_walsh_jan01.benchmark import make
from .gate import RepairGate
from . import parity,structured,layered
from .benchmark import mutated,validate

class Robust(unittest.TestCase):
    def build(self,seed=22971,regime='mixed',n=24):
        b,s,p,r=make(seed,n,regime);g=RepairGate(b,CodecPolicy(('sense',),seed,'compact','context',n*4096+65536,1<<20,128<<10),1<<30);self.assertGreater(len(g.issued.pages),1);return g,s,p,r
    def test_exact_parity_marked_data_and_sidecar(self):
        g,*_=self.build();p=g.issued.pages[0];d=parity.PageDescriptor.from_page(p);h,r=parity.enroll((d,),p.payload,640,1);symbols=parity.unpack9(r,sum(h.counts));symbols[:min(2,len(symbols))]=-1;missing=tuple(range(min(8,len(p.payload))));st,out=parity.repair((d,),h,mutated(p.payload,missing),missing,symbols);self.assertEqual(st,'exact_repaired');self.assertEqual(out,p.payload)
    def test_unmarked_corruption_and_seal_refusal(self):
        g,*_=self.build();p=g.issued.pages[0];d=parity.PageDescriptor.from_page(p);h,r=parity.enroll((d,),p.payload,640,1);symbols=parity.unpack9(r,sum(h.counts));st,out=parity.repair((d,),h,mutated(p.payload,(0,),1),(0,),symbols);self.assertIsNone(out);self.assertNotEqual(st,'exact_repaired')
    def test_atomic_exact_repair_preserves_generation(self):
        g,*_=self.build();old=g.issued;root=old.source_seal;gen=old.generation;epoch=old.epoch;target=old.pages[0];payload=target.payload;t=g.enroll_repair(0,extra_cap=640);before=g.allocation()['combined'];self.assertGreater(t.extra,0);missing=tuple(range(8));object.__setattr__(target,'payload',mutated(payload,missing));self.assertFalse(old.current());r=g.repair_page(t,missing);self.assertEqual(r['status'],'exact_repaired');new=g.issued;self.assertTrue(new.current());self.assertFalse(old.current());self.assertEqual(new.generation,gen);self.assertEqual(new.epoch,epoch);self.assertEqual(new.source_seal,root);self.assertEqual(new.pages[0].payload,payload);self.assertEqual(r['reused'],len(old.pages)-1);self.assertTrue(all(a is b for a,b in zip(old.pages[1:],new.pages[1:])));self.assertLess(g.allocation()['combined'],before);self.assertEqual(g.repair_page(t,missing)['status'],'stale_or_invalid_ticket')
    def test_other_page_corrupt_refuses_and_no_source_substitute(self):
        g,*_=self.build();old=g.issued;p,q=old.pages[:2];t=g.enroll_repair(0,extra_cap=640);object.__setattr__(p,'payload',mutated(p.payload,(0,)));object.__setattr__(q,'payload',mutated(q.payload,(),0));self.assertEqual(g.repair_page(t,(0,))['status'],'stale_or_invalid_ticket');self.assertIs(g.issued,old);self.assertFalse(old.current())
    def test_redundancy_cap_and_ticket_metadata(self):
        g,*_=self.build();old=g.issued;cap=g.combined_budget;g.combined_budget=g.allocation()['combined'];
        with self.assertRaisesRegex(ValueError,'redundancy hard combined cap'):g.enroll_repair(0,extra_cap=640)
        self.assertTrue(old.current());g.combined_budget=cap;t=g.enroll_repair(0,extra_cap=640);object.__setattr__(t,'extra',0);self.assertEqual(g.repair_page(t,())['status'],'stale_or_invalid_ticket')
    def test_source_epoch_revision_revoke_stales_ticket(self):
        g,states,places,receipts=self.build();old=g.issued;t=g.enroll_repair(0,extra_cap=640);w='datum-0000';d=g.commit(g.prepare(old,(Write(report('obs-spare','red','spare',states[w],place=places[w]),None),)));m=g.build_candidate(d);i=g.issue(m,d);self.assertEqual(i.generation,old.generation);self.assertGreater(i.epoch,old.epoch);self.assertEqual(g.repair_page(t,())['status'],'stale_or_invalid_ticket')
        t=g.enroll_repair(0,extra_cap=640);key0=t.desc.slots[0].key;w=key0[5];self.assertIn(w,receipts);d=g.commit(g.prepare(i,tuple(Revoke(x)for x in receipts[w])));r=g.issue(g.build_candidate(d),d);self.assertTrue(r.current());self.assertEqual(g.repair_page(t,())['status'],'stale_or_invalid_ticket');self.assertIsNone(r.read_batch((key0,))[0][1])
    def structured_gate(self,seed=22973):
        g,states,places,_=self.build(seed,'skew',24);old=g.issued;w='datum-0000';d=g.commit(g.prepare(old,(Write(report('obs-spare','red','spare',states[w],place=places[w]),None),)));pages=list(old.pages);p=pages[0];raw=CompactPage.capture(g.owner,p.slots,p.width,p.seed,p.geo,policy=RAW);self.assertIsNotNone(raw);pages[0]=raw;m=CompactM.assemble(g.owner,g.policy,d.epoch,tuple(pages));g.issue(m,d);return g
    def test_structured_semantic_explicit_and_unmarked_refusal(self):
        g=self.structured_gate();old=g.issued;t=g.enroll_repair(0,method='structured',extra_cap=1400);p=old.pages[0];h=t.header;payload=p.payload;missing=tuple(range(h.prefix,min(len(payload),h.prefix+h.block_words*h.word)));object.__setattr__(p,'payload',mutated(payload,missing));r=g.repair_page(t,missing)
        self.assertEqual(r['status'],'semantic_candidate_only');self.assertFalse(old.current());r=g.repair_page(t,missing,allow_semantic=True);self.assertEqual(r['status'],'semantic_reissued');self.assertNotEqual(r['generation'],old.generation)
        self.assertTrue(g.issued.current());self.assertFalse(old.current());self.assertEqual(g.issued.epoch,old.epoch);self.assertEqual(g.issued.source_seal,old.source_seal)
        t=g.enroll_repair(0,method='structured',extra_cap=1400);p=g.issued.pages[0];object.__setattr__(p,'payload',mutated(p.payload,(),t.header.prefix+1));r=g.repair_page(t,(),allow_semantic=True);self.assertIn(r['status'],('unmarked_corruption','ordinal_or_prefix_refused'));self.assertFalse(g.issued.current())
    def test_full_flat_erasure_strong_equal_total_parity(self):
        g,*_=self.build(22977,'skew',12);s=g.issued.pages[0].slots[0];p=CompactPage.capture(g.owner,(s,),256,g.policy.seed,'flat');d=parity.PageDescriptor.from_page(p);h,r=parity.enroll((d,),p.payload,1024,1);missing=tuple(range(len(p.payload)));status,out=parity.repair((d,),h,bytes(len(p.payload)),missing,parity.unpack9(r,sum(h.counts)));self.assertEqual(status,'exact_repaired');self.assertEqual(out,p.payload)
    def test_no_source_substitute_when_parity_insufficient(self):
        g,*_=self.build(22979,'dense',24);i=max(range(len(g.issued.pages)),key=lambda i:g.issued.pages[i].width);old=g.issued;p=old.pages[i];t=g.enroll_repair(i,extra_cap=512);missing=tuple(range(len(p.payload)));object.__setattr__(p,'payload',bytes(len(p.payload)));r=g.repair_page(t,missing);self.assertNotIn(r['status'],('exact_repaired','semantic_reissued'));self.assertFalse(old.current());self.assertIs(g.issued,old)
    def test_hidden_competitor_index_omission_refused(self):
        from types import MappingProxyType
        g,*_=self.build();old=g.issued;t=g.enroll_repair(0,extra_cap=640);p=old.pages[0];idx=dict(old.memory._index);idx.pop(next(iter(idx)));object.__setattr__(old.memory,'_index',MappingProxyType(idx));object.__setattr__(p,'payload',mutated(p.payload,(0,)));self.assertEqual(g.repair_page(t,(0,))['status'],'stale_or_invalid_ticket');self.assertFalse(old.current())
    def test_layered_authenticated_partial_block_recovery(self):
        g,*_=self.build(22978,'skew',24);old=g.issued;p=old.pages[0];q=CompactPage.capture(g.owner,p.slots,p.width,p.seed,p.geo,policy=FIXED);self.assertIsNotNone(q);d=parity.PageDescriptor.from_page(q);h,ap,hashes,bp=layered.enroll(d,q.payload,1400);a=parity.unpack9(ap,h.anchor_r);b=parity.unpack9(bp,sum(h.counts));missing=tuple(range(h.prefix,min(len(q.payload),h.prefix+8)));status,payload,stats=layered.repair(d,h,mutated(q.payload,missing),missing,a,hashes,b);self.assertIn(status,('exact_repaired','semantic_proposal'));self.assertTrue(validate((d,),payload)[0]);self.assertGreater(stats['repaired_blocks'],0)
        status,payload,_=layered.repair(d,h,mutated(q.payload,(),h.prefix+1),(),a,hashes,b);self.assertIsNone(payload);self.assertEqual(status,'unmarked_corruption')
    def test_structured_source_free_proposal(self):
        g=self.structured_gate(22975);p=g.issued.pages[0];d=parity.PageDescriptor.from_page(p);h,ap,hashes=structured.enroll(d,p.payload,1400);missing=tuple(range(h.prefix,h.prefix+h.block_words*h.word));status,payload=structured.repair(d,h,mutated(p.payload,missing),missing,parity.unpack9(ap,h.anchor_r),hashes);self.assertIn(status,('exact_repaired','semantic_proposal'));self.assertTrue(validate((d,),payload)[0])
if __name__=='__main__':unittest.main()
