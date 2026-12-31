import unittest,numpy as np
from .grouped_derived_field import GroupedDerivedField
from .temporal_forecast_lease import TemporalForecastLease
from .temporal_uncertainty import TemporalUncertaintyLease,CAL_PREDICATES
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..hkb.relation_example import event
from ..global_merge.experience_core import ExperienceCore
class TemporalUncertaintyTest(unittest.TestCase):
    def test_group_disjoint_finite_sample_and_stale(self):
        scope='motion';context='equal-duration-075s-window-v1';predicate='next-window';body=KnowledgeBody('uncertainty-test',[f'x{i}' for i in range(12)]+['sensor'],{k:('prior','future') for k in (predicate,)+CAL_PREDICATES},deep_limit=4096);core=ExperienceCore(body,'temporal-uncertainty',scope=scope);rng=np.random.default_rng(42);packets=[]
        def enc(v):return {LABELS[j]:[max(-float(z),0),1-abs(float(z)),max(float(z),0)] for j,z in enumerate(v)}
        def pkt(i,g,k,part,a,b):
            x,y=enc(a),enc(b);return event(f'x{i}',g,f'x{i}',k,'sensor',partition=part,scope=scope,context=context,before=x,after=y,before_levels={z:0 for z in x},after_levels={z:0 for z in y})
        for i in range(6):
            a=rng.uniform(-.4,.4,47);packets.append(pkt(i,f'g{i}',predicate,'fit' if i<4 else 'validate',a,np.roll(a,1)))
        for h in range(2):
            a=rng.uniform(-.4,.4,47)
            for j,k in enumerate(CAL_PREDICATES):packets.append(pkt(6+3*h+j,f'cal{h}',k,'validate',a,np.roll(a,j+1)))
        r=tuple(z.receipt for z in core.revise(tuple(packets),expected_digest=core.digest()));m=GroupedDerivedField(core,r[:6],expected_generation=core.digest(),scope=scope,context=context,predicate=predicate);t=TemporalForecastLease(core,m,expected_generation=core.digest());p=TemporalUncertaintyLease(core,t,r[6:],expected_generation=core.digest());q=np.arange(47)/50;f=p.read(core,q,expected_generation=core.digest(),target_coverage=.5);self.assertEqual(f.calibration_groups,2);self.assertIsNotNone(f.rms_radius);self.assertFalse(f.execution_permitted);self.assertIsNone(p.read(core,q,expected_generation=core.digest(),target_coverage=.9).rms_radius);novel=TemporalUncertaintyLease(core,t,r[6:],expected_generation=core.digest(),novelty_scaling=True);self.assertIsNotNone(novel.read(core,q,expected_generation=core.digest(),target_coverage=.5).rms_radius);self.assertIsNone(novel.read(core,q,expected_generation=core.digest(),target_coverage=.9).rms_radius);self.assertNotEqual(novel.calibration_pin,p.calibration_pin)
        with self.assertRaises(ValueError):TemporalUncertaintyLease(core,t,r[6:]+(r[6],),expected_generation=core.digest())
        core.revise(revocations=(r[6],),expected_digest=core.digest())
        with self.assertRaises(ValueError):p.read(core,q,expected_generation=core.digest(),target_coverage=.5)
