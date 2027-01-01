import unittest
from dataclasses import replace
from ..hkb.bound_world import report
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import Slot,_probe
from ..hkb.compact_hybrid import CompactPage
from ..hkb.joint import factual
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_hkb_delta_issuance_jan01.issuance import Write
from ..purple_hkb_delta_issuance_jan01.directory import records,seal
from ..purple_compact_sole_jan01.carrier import CodecPolicy,CompactM,raw_cost
from ..purple_compact_sole_jan01.gate import combined_cost,initial_descriptors
from ..purple_hkb_delta_issuance_jan01.issuance import Incidence
from ..purple_compact_walsh_jan01.benchmark import make
from ..purple_compact_walsh_jan01.walsh import WalshCache
from ..purple_compact_structure_jan01.planner import PlanPolicy
from .gate import ScaleGate
from .planner import ScalePolicy,ScaleGeometry,chunks,compress,scale_allocate
from .session import ScaleSession
class Scale(unittest.TestCase):
    def build(self,seed=22571,n=18,p=ScalePolicy(chunk_slots=6,global_states=8),layout=32768):
        b,states,places,receipts=make(seed,n,'mixed');g=ScaleGate(b,CodecPolicy(('sense',),seed,'compact','sticky',layout,256<<10,128<<10),1<<30,p);return g,states,places,receipts
    def test_chunks_complete_without_cross_domain(self):
        slots=[Slot(('lab',f'ctx-{i//5}',7,'sense','agent',f'w{i:03}','patient'),1,'0'*64)for i in range(31)];g={('lab',7,'sense','agent','patient'):slots};parts=list(chunks(g,8));self.assertEqual({s.key for p in parts for s in p},{s.key for s in slots});self.assertTrue(all(len(p)<=8 for p in parts));self.assertEqual(sum(map(len,parts)),len(slots))
    def test_beam_min_exact(self):
        states={i:(100.-i,(i,))for i in range(64)};out=compress(states,8);self.assertEqual(len(out),8);self.assertEqual(min(out),0);self.assertIn(63,out);self.assertTrue(all(v==states[k]for k,v in out.items()))
    def test_small_partition_source_exact(self):
        g,states,places,_=self.build();keys=tuple(key(w,places[w])for w in states);s=ScaleSession(g.issued,WalshCache(1<<20,0));self.assertTrue(all(st=='recovered'and _same_field(f,factual(g.owner,_probe(k)).paired)for k,(st,f)in zip(keys,s.read_batch(keys))))
        self.assertEqual(set(g.issued.memory._index),set(records(g.issued.root)));self.assertLessEqual(g.geometry.scale_stats['peak_global_states'],8)
    def test_local_repair_and_cache_source_epoch(self):
        g,states,places,_=self.build();old=g.issued;w='datum-0000';state=dict(states[w]);state[next(i for i in range(64)if i not in state)]=(.2,.3,.5)
        op=tuple(Write(report('obs-'+w,c,w,state,revision=1,place=places[w]),0)for c in ('red','blue'));delta=g.commit(g.prepare(old,op));m=g.build_candidate(delta);r=g.issue(m,delta);unchanged={id(p)for p in old.pages if all(s.key in records(delta.root)and tuple(records(delta.root)[s.key])==(hex(s.mask),s.proof)for s in p.slots)};self.assertEqual({id(p)for p in old.pages}&{id(p)for p in r.pages},unchanged)
        old=r;builds=g.geometry.stats['builds'];delta=g.commit(g.prepare(old,(Write(report('obs-spare','red','spare',states[w],place=places[w]),None),)));m=g.build_candidate(delta);self.assertEqual(m.generation,old.generation);self.assertEqual(g.geometry.stats['builds'],builds);self.assertGreater(delta.epoch,old.epoch);self.assertFalse(old.current());self.assertTrue(g.issue(m,delta).current())
    def test_hard_cap_and_omission(self):
        g,states,places,_=self.build();old=g.issued;w='datum-0000';before=g.allocation()['combined'];delta=g.commit(g.prepare(old,(Write(report('obs-spare','red','spare',states[w],place=places[w]),None),)));m=g.build_candidate(delta)
        bad=CompactM.assemble(g.owner,g.policy,delta.epoch,m.pages[:-1]);g.combined_budget=before;cap=before
        with self.assertRaises(ValueError):g.issue(bad,delta)
        with self.assertRaises(ValueError):g.issue(m,delta)
        self.assertIs(g.pending,delta);self.assertEqual(g.combined_budget,cap);self.assertFalse(old.current());need=combined_cost(m,g.incidence,delta.root)['combined'];self.assertGreater(need,before);self.assertTrue(g.issue(m,delta,budget=need).current());self.assertEqual(g.allocation()['combined'],need)
    def test_local_absorption_under_hard_structural_cap(self):
        seed=22579;b,states,places,_=make(seed,6,'skew');base=CodecPolicy(('sense',),seed,'compact','sticky',32768,256<<10,128<<10)
        ds=initial_descriptors(b,Incidence(b),base)[0];ss=tuple(Slot(k,int(v[0],16),v[1])for k,v in sorted(ds.items()))
        cap=raw_cost(ss,256,'hybrid')+256;policy=replace(base,layout_budget=cap);g=ScaleGate(b,policy,1<<30);self.assertEqual(len(g.issued.pages),1);old=g.issued.pages[0];w='datum-0000'
        d=g.commit(g.prepare(g.issued,(Write(report('obs-spare','red','spare',states[w],place=places[w]),None),)));g.issue(g.build_candidate(d),d)
        d=g.commit(g.prepare(g.issued,(Write(report('obs-spare','blue','spare',states[w],place=places[w]),None),)));m=g.build_candidate(d)
        self.assertEqual(m.stats['absorbed_page_seals'],(old.seal,));self.assertFalse(m.stats['global_fallback']);self.assertLessEqual(m.stats['structural_cost'],cap);r=g.issue(m,d);self.assertTrue(r.current());self.assertEqual(set(r.memory._index),set(records(r.root)))
        self.assertEqual(r.read_batch((key('spare',places[w]),))[0][0],'recovered')
    def test_two_page_compaction_when_metadata_cannot_fit(self):
        seed=22580;b,states,places,_=make(seed,6,'skew');base=CodecPolicy(('sense',),seed,'compact','sticky',32768,256<<10,128<<10)
        ds=initial_descriptors(b,Incidence(b),base)[0];ss=tuple(Slot(k,int(v[0],16),v[1])for k,v in sorted(ds.items()))
        cap=sum(raw_cost((s,),256,'hybrid')for s in ss);policy=replace(base,layout_budget=cap);g=ScaleGate(b,policy,1<<30);w='datum-0000'
        d=g.commit(g.prepare(g.issued,(Write(report('obs-spare','red','spare',states[w],place=places[w]),None),)))
        # Construct a deliberately fragmented but fully source-qualified sole M
        # under the exact unchanged raw cap; no fake facts or second authority.
        pages=tuple(CompactPage.capture(b,(s,),256,seed,'hybrid')for s in ss);m=CompactM.assemble(b,policy,d.epoch,pages);r=g.issue(m,d);self.assertTrue(r.current());self.assertEqual(len(r.pages),len(ss))
        d=g.commit(g.prepare(g.issued,(Write(report('obs-spare','blue','spare',states[w],place=places[w]),None),)));m=g.build_candidate(d)
        self.assertEqual(len(m.stats['absorbed_page_seals']),2);self.assertFalse(m.stats['global_fallback']);self.assertLessEqual(m.stats['structural_cost'],cap);r=g.issue(m,d);self.assertTrue(r.current());self.assertEqual(set(r.memory._index),set(records(r.root)));self.assertGreater(g.geometry.scale_stats['pair_absorb_attempts'],0)
        self.assertEqual(r.read_batch((key('spare',places[w]),))[0][0],'recovered')
    def test_external_candidate_cannot_exceed_fixed_raw_layout(self):
        seed=22582;b,states,places,_=make(seed,6,'skew');base=CodecPolicy(('sense',),seed,'compact','sticky',32768,256<<10,128<<10)
        ds=initial_descriptors(b,Incidence(b),base)[0];ss=tuple(Slot(k,int(v[0],16),v[1])for k,v in sorted(ds.items()));cap=raw_cost(ss,256,'hybrid')+256;policy=replace(base,layout_budget=cap);g=ScaleGate(b,policy,1<<30);w='datum-0000'
        d=g.commit(g.prepare(g.issued,(Write(report('obs-spare','red','spare',states[w],place=places[w]),None),)))
        pages=tuple(CompactPage.capture(b,(s,),256,seed,'hybrid')for s in ss);m=CompactM.assemble(b,policy,d.epoch,pages)
        self.assertGreater(sum(raw_cost(p.slots,p.width,p.geo)for p in m.pages),cap)
        with self.assertRaisesRegex(ValueError,'hard raw layout cap'):g.issue(m,d)
        self.assertIs(g.pending,d);self.assertEqual(g.policy.layout_budget,cap);self.assertTrue(g.issue(g.build_candidate(d),d).current())
    def test_refusal_inventory_and_work(self):
        with self.assertRaises(ValueError):self.build(p=ScalePolicy(chunk_slots=6,max_slots=6))
        with self.assertRaises(ValueError):self.build(p=ScalePolicy(plan=PlanPolicy(work_budget=1),chunk_slots=6))
        with self.assertRaises(ValueError):self.build(layout=1)
if __name__=='__main__':unittest.main()
