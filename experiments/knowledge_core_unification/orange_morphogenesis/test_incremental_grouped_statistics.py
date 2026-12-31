import unittest,numpy as np
from .incremental_grouped_statistics import IncrementalGroupedStatistics
from .grouped_derived_field import GroupedDerivedField
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..hkb.relation_example import event
from ..global_merge.experience_core import ExperienceCore

class IncrementalStatisticsTest(unittest.TestCase):
    def test_independent_update_guards_and_parity(self):
        rng=np.random.default_rng(300);scope='motion';context='sensor-context';predicate='step';kw=dict(scope=scope,context=context,predicate=predicate);c=ExperienceCore(KnowledgeBody('stats',[f'x{i}' for i in range(12)]+['sensor'],{predicate:('prior','future')},deep_limit=4096),'stats',scope=scope)
        def packet(i,g=None,part=None):
            x=rng.uniform(-.45,.45,47);y=np.roll(x,1);enc=lambda v:{LABELS[j]:[max(-float(z),0),1-abs(float(z)),max(float(z),0)] for j,z in enumerate(v)};u,v=enc(x),enc(y);return event(f'x{i}',g or f'g{i}',f'x{i}',predicate,'sensor',partition=part or ('fit' if i<6 else 'validate'),scope=scope,context=context,before=u,after=v,before_levels={k:0 for k in u},after_levels={k:0 for k in v})
        rr=tuple(z.receipt for z in c.revise(tuple(packet(i) for i in range(9)),expected_digest=c.digest()));m=IncrementalGroupedStatistics(c,rr,expected_generation=c.digest(),**kw);q=rng.uniform(-1,1,(20,47));a=GroupedDerivedField(c,rr,expected_generation=c.digest(),**kw);np.testing.assert_allclose(m.predict(c,q,expected_generation=c.digest()),a.predict(c,q,expected_generation=c.digest()),atol=1e-10)
        x=c.revise((packet(9,part='fit'),),expected_digest=c.digest())[0].receipt
        with self.assertRaises(ValueError):m.predict(c,q,expected_generation=c.digest())
        n=m.add_independent(c,x,expected_generation=c.digest());b=GroupedDerivedField(c,rr+(x,),expected_generation=c.digest(),**kw);np.testing.assert_allclose(n.predict(c,q,expected_generation=c.digest()),b.predict(c,q,expected_generation=c.digest()),atol=1e-10);self.assertEqual(n.fit_groups,m.fit_groups+1);self.assertFalse(n._G.flags.writeable)
        with self.assertRaises(ValueError):n.add_independent(c,x,expected_generation=c.digest())
        foreign=ExperienceCore.restore(c.snapshot())
        with self.assertRaises(ValueError):n.add_independent(foreign,x,expected_generation=foreign.digest())
        y=c.revise((packet(10,g='g9',part='fit'),),expected_digest=c.digest())[0].receipt
        with self.assertRaises(ValueError):n.add_independent(c,y,expected_generation=c.digest())
        c.revise(revocations=(rr[0],),expected_digest=c.digest());z=c.revise((packet(11,part='fit'),),expected_digest=c.digest())[0].receipt
        with self.assertRaises(ValueError):n.add_independent(c,z,expected_generation=c.digest())
