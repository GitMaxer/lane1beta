import unittest,numpy as np
from hashlib import sha256
from ..global_merge.experience_core import ExperienceCore
from ..hkb.bound_world import world,report,HOME
from .reliable_chart_delta import principal_delta
from .experience_chart_archive import qualified_pack,qualified_unpack
from .prepared_experience_chart import PreparedExperienceChart
class PreparedChartTest(unittest.TestCase):
    def test_exact_requalification_foreign_and_close(self):
        w=world(9547,4);core=ExperienceCore(w.body,'prepared-chart',scope=HOME[0]);receipts=tuple(w.receipts['held-0'])
        rng=np.random.default_rng(42);u,_=np.linalg.qr(rng.normal(size=(47,14)));v,_=np.linalg.qr(rng.normal(size=(47,14)));d=principal_delta(u,v).select([0,2,4,6])
        qual=dict(expected_generation=core.digest(),scope=HOME[0],context=HOME[1],model_pin=sha256(b'prepared fixture').hexdigest())
        raw=qualified_pack(core,d,receipts,**qual);q=PreparedExperienceChart(core,raw,u,receipts,**qual);x=rng.normal(size=(8,47))
        np.testing.assert_array_equal(q.project(core,x,expected_generation=core.digest()),qualified_unpack(core,raw,u,receipts,**qual).project(x,u))
        other=ExperienceCore.restore(core.snapshot())
        with self.assertRaises(ValueError):q.project(other,x,expected_generation=other.digest())
        core.revise((report('obs-held-1','red','held-1',w.states['held-2'],1),),expected_digest=core.digest())
        with self.assertRaises(ValueError):q.project(core,x,expected_generation=core.digest())
        qual['expected_generation']=core.digest();q2=PreparedExperienceChart(core,raw,u,receipts,**qual)
        np.testing.assert_array_equal(q2.project(core,x,expected_generation=core.digest()),d.project(x,u))
        q2.close()
        with self.assertRaises(ValueError):q2.project(core,x,expected_generation=core.digest())
