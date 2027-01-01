import unittest
from dataclasses import replace
import numpy as np
from ..hkb.bound_world import report
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import Slot,_probe
from ..hkb.joint import factual
from ..hkb.budget_pages import _geometry
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_hkb_delta_issuance_jan01.issuance import Write
from ..purple_hkb_delta_issuance_jan01.directory import records,seal
from ..purple_compact_walsh_jan01.benchmark import make
from ..purple_compact_walsh_jan01.walsh import WalshCache
from ..purple_compact_sole_jan01.carrier import CodecPolicy,CompactM
from ..purple_compact_sole_jan01.gate import CompactGate,combined_cost
from .gate import StructuralGate
from .planner import PlanPolicy,Geometry,materialize,frontier
from .session import StructuralSession
class Structural(unittest.TestCase):
    def build(self,seed=22381,n=12,regime='mixed',plan=PlanPolicy(),layout=32768,cap=1<<30):
        b,states,places,receipts=make(seed,n,regime);p=CodecPolicy(('sense',),seed,'compact','sticky',layout,256<<10,128<<10)
        return StructuralGate(b,p,cap,plan),states,places,receipts
    def test_exact_gram_full_condition(self):
        g,*_=self.build();slots=[s for p in g.issued.pages for s in p.slots];count=0
        for i in range(0,len(slots)-2,2):
            ss=tuple(sorted(slots[i:i+3],key=lambda s:s.key));cache=Geometry(g.policy.seed,PlanPolicy(work_budget=16<<20))
            for w in (256,512):
                for mode in ('bound','hybrid'):
                    if 4*sum(s.mask.bit_count()for s in ss)>w*.9:continue
                    actual=cache.check(ss,w,mode);reference=_geometry(tuple((s.key,s.mask)for s in ss),g.policy.seed,w,mode)
                    self.assertEqual(actual is None,reference is None)
                    if actual:self.assertAlmostEqual(actual[0],reference,places=6)
                    count+=1
        self.assertGreaterEqual(count,16)
    def test_exact_live_fields_and_provenance(self):
        g,states,places,_=self.build();keys=tuple(key(w,places[w])for w in states)
        s=StructuralSession(g.issued,WalshCache(1<<20,0));out=s.read_batch(keys)
        self.assertTrue(all(st=='recovered'and _same_field(f,factual(g.owner,_probe(k)).paired)for k,(st,f)in zip(keys,out)))
        self.assertEqual(set(g.issued.memory._index),set(records(g.issued.root)))
    def test_local_repair_and_stale(self):
        g,states,places,_=self.build();old=g.issued;session=StructuralSession(old,WalshCache(1<<20,0));w='datum-0000';state=dict(states[w]);state[next(i for i in range(64)if i not in state)]=(.2,.3,.5)
        op=tuple(Write(report('obs-'+w,c,w,state,revision=1,place=places[w]),0)for c in ('red','blue'));delta=g.commit(g.prepare(old,op));k=key(w,places[w]);self.assertEqual(session.read_batch((k,)),(('stale_or_pending',None),))
        m=g.build_candidate(delta);r=g.issue(m,delta);unchanged={id(p)for p in old.pages if all(s.key in records(delta.root)and tuple(records(delta.root)[s.key])==(hex(s.mask),s.proof)for s in p.slots)}
        self.assertEqual({id(p)for p in old.pages}&{id(p)for p in r.pages},unchanged);self.assertFalse(old.current());self.assertTrue(r.current());self.assertFalse(m.stats['global_fallback'])
    def test_hard_combined_budget_pending_retry(self):
        g,states,places,_=self.build();old=g.issued;g.combined_budget=g.allocation()['combined'];w='datum-0000';caps=g.combined_budget
        op=(Write(report('obs-spare','red','spare',states[w],place=places[w]),None),);delta=g.commit(g.prepare(old,op));candidate=g.build_candidate(delta);self.assertEqual(candidate.generation,old.generation);self.assertEqual(seal(delta.root),seal(old.root));self.assertGreater(delta.epoch,old.epoch)
        need=combined_cost(candidate,g.incidence,delta.root)['combined'];self.assertGreater(need,caps)
        with self.assertRaises(ValueError):g.issue(candidate,delta)
        self.assertIs(g.pending,delta);self.assertFalse(old.current());r=g.issue(candidate,delta,budget=need);self.assertTrue(r.current());self.assertEqual(g.allocation()['combined'],need)
    def test_refuse_tamper_and_omission(self):
        g,states,places,_=self.build();old=g.issued;w='datum-0000';delta=g.commit(g.prepare(old,(Write(report('obs-spare','red','spare',states[w],place=places[w]),None),)))
        m=g.build_candidate(delta);missing=CompactM.assemble(g.owner,g.policy,delta.epoch,m.pages[:-1]);self.assertFalse(g.issued.current())
        with self.assertRaises(ValueError):g.issue(missing,delta)
        self.assertIs(g.pending,delta);self.assertTrue(g.issue(m,delta).current())
    def test_work_and_structural_limits(self):
        with self.assertRaises(ValueError):self.build(plan=PlanPolicy(work_budget=1))
        with self.assertRaises(ValueError):self.build(layout=1)
        with self.assertRaises(ValueError):self.build(plan=PlanPolicy(max_domain_slots=1))
    def test_no_values_or_proofs_in_geometry_cache(self):
        g,*_=self.build();ss=g.issued.pages[0].slots;cache=Geometry(g.policy.seed,PlanPolicy())
        a=cache.check(ss,g.issued.pages[0].width,g.issued.pages[0].geo);b=cache.check(tuple(replace(s,proof='0'*64)for s in ss),g.issued.pages[0].width,g.issued.pages[0].geo)
        self.assertEqual(a,b);self.assertEqual(cache.stats['hits'],1);self.assertLessEqual(cache.bytes,cache.policy.decision_budget);self.assertLessEqual(cache.pairs.bytes,cache.policy.pair_budget)
if __name__=='__main__':unittest.main()
