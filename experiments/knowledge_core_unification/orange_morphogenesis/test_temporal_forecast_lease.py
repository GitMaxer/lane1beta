import unittest,numpy as np
from dataclasses import replace
from .grouped_derived_field import GroupedDerivedField
from .temporal_forecast_lease import TemporalForecastLease
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..hkb.relation_example import event
from ..global_merge.experience_core import ExperienceCore

class TemporalForecastLeaseTest(unittest.TestCase):
    def test_inference_chain_and_stale_refusal(self):
        rng=np.random.default_rng(42);scope='motion';context='equal-duration-075s-window-v1';predicate='next-window';body=KnowledgeBody('temporal-test',[f'x{i}' for i in range(9)]+['sensor'],{predicate:('prior','future')},deep_limit=4096);core=ExperienceCore(body,'temporal-test',scope=scope)
        packets=[]
        for i in range(8):
            a=rng.uniform(-.4,.4,47);b=np.roll(a,1)
            def enc(v):return {LABELS[j]:[max(-float(z),0),1-abs(float(z)),max(float(z),0)] for j,z in enumerate(v)}
            f,g=enc(a),enc(b);packets.append(event(f'x{i}',f'g{i}',f'x{i}',predicate,'sensor',partition='fit' if i<6 else 'validate',scope=scope,context=context,before=f,after=g,before_levels={k:0 for k in f},after_levels={k:0 for k in g}))
        r=tuple(z.receipt for z in core.revise(tuple(packets),expected_digest=core.digest()));m=GroupedDerivedField(core,r,expected_generation=core.digest(),scope=scope,context=context,predicate=predicate);p=TemporalForecastLease(core,m,expected_generation=core.digest());q=np.arange(47)/50;f=p.read(core,q,expected_generation=core.digest(),horizon=3);self.assertEqual(f.evidence_kind,'inferred');self.assertFalse(f.execution_permitted);self.assertTrue(p.verify(core,q,f,expected_generation=core.digest()));self.assertFalse(f.steps[0].state.flags.writeable);self.assertEqual(f.steps[0].output_sha256,f.steps[1].input_sha256);many=p.read_many(core,np.stack([q,q*.5]),expected_generation=core.digest(),horizon=3);self.assertEqual(many[0].steps[-1].chain_sha256,f.steps[-1].chain_sha256);self.assertTrue(p.verify(core,q*.5,many[1],expected_generation=core.digest()))
        with self.assertRaises(ValueError):p.read_many(core,np.zeros((0,47)),expected_generation=core.digest(),horizon=3)
        with self.assertRaises(ValueError):p.verify(core,q,replace(f,execution_permitted=True),expected_generation=core.digest())
        with self.assertRaises(ValueError):p.verify(core,q,replace(f,steps=(replace(f.steps[0],chain_sha256='0'*64),)+f.steps[1:]),expected_generation=core.digest())
        with self.assertRaises(ValueError):p.read(core,q,expected_generation=core.digest(),horizon=9)
        other=ExperienceCore.restore(core.snapshot())
        with self.assertRaises(ValueError):p.read(other,q,expected_generation=other.digest(),horizon=3)
        core.revise(revocations=(r[0],),expected_digest=core.digest())
        with self.assertRaises(ValueError):p.verify(core,q,f,expected_generation=core.digest())
