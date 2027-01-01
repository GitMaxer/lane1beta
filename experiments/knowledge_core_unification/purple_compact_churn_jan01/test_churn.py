import unittest
from dataclasses import replace
from ..hkb.bound_world import report
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import Slot
from ..hkb.compact_hybrid import CompactPage
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Incidence
from ..purple_hkb_delta_issuance_jan01.directory import records,seal
from ..purple_compact_sole_jan01.carrier import CodecPolicy,CompactM,raw_cost
from ..purple_compact_sole_jan01.gate import initial_descriptors
from ..purple_compact_walsh_jan01.benchmark import make
from ..purple_compact_scale_jan01.planner import ScalePolicy
from .gate import ChurnGate
from .planner import ChurnPolicy
from .world import preregister,CYCLES
class Churn(unittest.TestCase):
    def fragmented(self,policy,seed=22671):
        b,states,places,_=make(seed,6,'skew');base=CodecPolicy(('sense',),seed,'compact','sticky',32768,256<<10,128<<10)
        ds=initial_descriptors(b,Incidence(b),base)[0];ss=tuple(Slot(k,int(v[0],16),v[1])for k,v in sorted(ds.items()));cap=sum(raw_cost((s,),256,'hybrid')for s in ss);p=replace(base,layout_budget=cap);g=ChurnGate(b,p,1<<30,policy);w='datum-0000'
        d=g.commit(g.prepare(g.issued,(Write(report('obs-spare','red','spare',states[w],place=places[w]),None),)))
        pages=tuple(CompactPage.capture(b,(s,),256,seed,'hybrid')for s in ss);m=CompactM.assemble(b,p,d.epoch,pages);r=g.issue(m,d);self.assertTrue(r.current());self.assertEqual(len(r.pages),len(ss))
        return g,states,places
    def qualify(self,g,states,places):
        w='datum-0000';return g.commit(g.prepare(g.issued,(Write(report('obs-spare','blue','spare',states[w],place=places[w]),None),)))
    def test_explicit_pending_same_cap_recovery_no_global(self):
        g,s,p=self.fragmented(ChurnPolicy(scale=ScalePolicy(absorb_candidates=0,absorb_pairs=0),allow_global=False));old=g.issued;cap=g.combined_budget;raw=g.policy.layout_budget;d=self.qualify(g,s,p)
        with self.assertRaisesRegex(ValueError,'explicit rebuild required'):g.build_candidate(d)
        self.assertIs(g.pending,d);self.assertIs(g.issued,old);self.assertFalse(old.current());self.assertEqual(old.read_batch((key('spare',p['datum-0000']),)),(('stale_or_pending',None),));self.assertEqual(g.combined_budget,cap)
        m=g.build_candidate(d,rebuild=True);r=g.issue(m,d,budget=cap);self.assertTrue(r.current());self.assertLessEqual(m.stats['structural_cost'],raw);self.assertEqual(g.combined_budget,cap)
    def test_public_explicit_recovery_pins_caps(self):
        g,s,p=self.fragmented(ChurnPolicy(scale=ScalePolicy(absorb_candidates=0,absorb_pairs=0),allow_global=False));w='datum-0000';old=g.issued;cap=g.combined_budget;raw=g.policy.layout_budget
        change=g.write((Write(report('obs-spare','blue','spare',s[w],place=p[w]),None),));self.assertEqual(change.status,'source_committed_memory_pending');d=g.pending;self.assertFalse(old.current())
        with self.assertRaisesRegex(ValueError,'cap mismatch'):g.recover_explicit(d,expected_cap=cap+1,expected_raw_cap=raw)
        self.assertIs(g.pending,d);self.assertEqual(g.combined_budget,cap)
        change=g.recover_explicit(d,expected_cap=cap,expected_raw_cap=raw);self.assertEqual(change.status,'source_and_memory_current');self.assertTrue(g.issued.current());self.assertIsNone(g.pending);self.assertEqual(g.combined_budget,cap)
    def test_triple_local_absorption_actual_source(self):
        g,s,p=self.fragmented(ChurnPolicy(scale=ScalePolicy(absorb_pairs=0),absorb_triples=8));old=g.issued;d=self.qualify(g,s,p);m=g.build_candidate(d);self.assertEqual(len(m.stats['absorbed_page_seals']),3);self.assertFalse(m.stats['global_fallback']);r=g.issue(m,d);self.assertTrue(r.current());self.assertEqual(set(r.memory._index),set(records(r.root)));self.assertEqual(r.read_batch((key('spare',p['datum-0000']),))[0][0],'recovered');self.assertEqual(len({id(q)for q in old.pages}&{id(q)for q in r.pages}),len(old.pages)-3)
    def test_local_geometry_check_limit_pending(self):
        b,states,places,_=make(22674,12,'mixed');g=ChurnGate(b,CodecPolicy(('sense',),22674,'compact','sticky',65536,256<<10,128<<10),1<<30,ChurnPolicy(max_local_checks=1));old=g.issued;w='datum-0004';place=places[w]
        # Two newly qualified addresses in one small neighborhood force more
        # than one geometric candidate check, even on warm metadata caches.
        ops=tuple(Write(report(src,c,who,states[w],place=place),None)for src,who in (('obs-spare','spare'),('obs-alternate','datum-0006'))for c in ('red','blue'));d=g.commit(g.prepare(old,ops))
        with self.assertRaisesRegex(ValueError,'bounded local geometry checks exhausted'):g.build_candidate(d)
        self.assertEqual(g.geometry.local_checks,1);self.assertIsNone(g.geometry.local_limit);self.assertIs(g.pending,d);self.assertFalse(old.current());self.assertTrue(g.issue(g.build_candidate(d,rebuild=True),d).current())
    def test_source_only_epoch_no_new_geometry(self):
        b,states,places,_=make(22673,12,'mixed');g=ChurnGate(b,CodecPolicy(('sense',),22673,'compact','sticky',65536,256<<10,128<<10),1<<30,ChurnPolicy(max_local_checks=1));old=g.issued;w='datum-0000';d=g.commit(g.prepare(old,(Write(report('obs-spare','red','spare',states[w],place=places[w]),None),)));m=g.build_candidate(d);self.assertEqual(g.geometry.local_checks,0);self.assertEqual(m.generation,old.generation);self.assertEqual(seal(d.root),seal(old.root));self.assertGreater(d.epoch,old.epoch);self.assertFalse(old.current());self.assertTrue(g.issue(m,d).current())
    def test_preregister_deterministic_counts(self):
        a,ka,ha=preregister(22675,18,'mixed');b,kb,hb=preregister(22675,18,'mixed');self.assertEqual(ha,hb);self.assertEqual(ka,kb);self.assertEqual(len(a),CYCLES*7);self.assertEqual(sum(s.label.endswith('single-witness')for s in a),CYCLES);self.assertEqual(sum(s.label.endswith(('revoke-a','revoke-b'))for s in a),2*CYCLES)
if __name__=='__main__':unittest.main()
