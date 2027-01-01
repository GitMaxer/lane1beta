import unittest
from dataclasses import replace
from ..hkb.bound_world import report
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_hkb_delta_issuance_jan01.issuance import Write
from ..purple_compact_sole_jan01.carrier import CodecPolicy
from ..purple_compact_walsh_jan01.benchmark import make
from .gate import PlacementGate,MigrationPlan
from .controller import Controller,PlacementPolicy,fits,score
class Placement(unittest.TestCase):
    def build(self,seed=23081,n=24):
        b,s,p,_=make(seed,n,'skew');g=PlacementGate(b,CodecPolicy(('sense',),seed,'compact','sticky',32768,256<<10,128<<10),1<<30);self.assertGreaterEqual(len(g.issued.pages),2);return g,s,p
    def plan(self,g):
        old=g.issued
        for i,a in enumerate(old.pages):
            for j,b in enumerate(old.pages[i+1:],i+1):
                for x in a.slots:
                    for y in b.slots:
                        sa=tuple(sorted(tuple(s for s in a.slots if s!=x)+(y,),key=lambda s:s.key));sb=tuple(sorted(tuple(s for s in b.slots if s!=y)+(x,),key=lambda s:s.key))
                        if fits(sa,a.width)and fits(sb,b.width)and g.geometry.check(sa,a.width,a.geo)is not None and g.geometry.check(sb,b.width,b.geo)is not None:return MigrationPlan(old,old.epoch,old.source_seal,old.generation,(i,j),((sa,a.width,a.geo),(sb,b.width,b.geo)),10.,5.,100.,1.,g.policy.layout_budget,g.combined_budget)
        self.fail('no feasible pair test layout')
    def test_source_neutral_exact_migration_and_pin(self):
        g,s,p=self.build();old=g.issued;source=g.owner.dumps();plan=self.plan(g);r=g.migrate(plan);self.assertEqual(r['status'],'migrated');self.assertEqual(g.owner.dumps(),source);self.assertEqual(g.issued.epoch,old.epoch);self.assertEqual(g.issued.source_seal,old.source_seal);self.assertNotEqual(g.issued.generation,old.generation);self.assertFalse(old.current());self.assertTrue(g.issued.current());self.assertEqual(r['reused'],len(old.pages)-2)
        keys=tuple(key(w,p[w])for w in s);out=g.issued.read_batch(keys);self.assertTrue(all(st=='recovered'and _same_field(f,factual(g.owner,_probe(k)).paired)for k,(st,f)in zip(keys,out)))
        with self.assertRaisesRegex(ValueError,'stale migration'):g.migrate(plan)
    def test_omission_refused(self):
        g,*_=self.build();plan=self.plan(g);ss,w,geo=plan.partitions[0];bad=replace(plan,partitions=((ss[:-1],w,geo),plan.partitions[1]));old=g.issued
        with self.assertRaises(ValueError):g.migrate(bad)
        self.assertIs(g.issued,old);self.assertTrue(old.current())
    def test_source_only_epoch_retires_plan(self):
        g,s,p=self.build();plan=self.plan(g);old=g.issued;w='datum-0000';d=g.commit(g.prepare(old,(Write(report('obs-spare','red','spare',s[w],place=p[w]),None),)));g.issue(g.build_candidate(d),d);self.assertEqual(g.issued.generation,old.generation);self.assertGreater(g.issued.epoch,old.epoch)
        with self.assertRaisesRegex(ValueError,'stale migration'):g.migrate(plan)
    def test_context_start_static_payload_and_cap_pin(self):
        b,s,p,_=make(23085,24,'mixed');c,_,_,_=make(23085,24,'mixed');pol=CodecPolicy(('sense',),23085,'compact','sticky',32768,256<<10,128<<10);a=PlacementGate(b,pol,1<<30,context_start=True);z=PlacementGate(c,pol,1<<30,context_start=True);self.assertEqual(a.issued.generation,z.issued.generation);self.assertEqual(tuple(q.payload for q in a.issued.pages),tuple(q.payload for q in z.issued.pages))
        plan=self.plan(a);old=a.issued;a.combined_budget-=1
        with self.assertRaisesRegex(ValueError,'stale migration plan or caps'):a.migrate(plan)
        self.assertIs(a.issued,old);self.assertTrue(old.current())
    def test_history_bound_and_workload_proposal(self):
        g,*_=self.build(23083);a,b=g.issued.pages[:2];self.assertGreaterEqual(len(a.slots),2);self.assertGreaterEqual(len(b.slots),2);c=Controller(PlacementPolicy(history_bytes=8192,requests=32,maintenance_interval=4,horizon=256,min_relative=.01,amortization=0.))
        for i in range(32):c.observe((a.slots[i%2].key,b.slots[i%2].key))
        self.assertLessEqual(c.bytes,c.policy.history_bytes);plan,info=c.propose(g);self.assertIsNotNone(plan,info);self.assertLess(plan.predicted_after,plan.predicted_before);self.assertGreater(info['observed_touches_before'],info['observed_touches_after']);r=g.migrate(plan);self.assertEqual(r['status'],'migrated');c.committed(plan);self.assertLessEqual(c.bytes,c.policy.history_bytes)
if __name__=='__main__':unittest.main()
