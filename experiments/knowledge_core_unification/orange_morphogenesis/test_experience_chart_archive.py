import unittest,numpy as np
from hashlib import sha256
from ..global_merge.experience_core import ExperienceCore
from ..hkb.bound_world import world,report,HOME
from .reliable_chart_delta import principal_delta
from .experience_chart_archive import qualified_pack,qualified_unpack
class QualifiedChartTests(unittest.TestCase):
    def setUp(self):
        self.w=world(9547,4);self.core=ExperienceCore(self.w.body,'chart-contract',scope=HOME[0])
        self.receipts=tuple(self.w.receipts['held-0'])
        rng=np.random.default_rng(16);self.u,_=np.linalg.qr(rng.normal(size=(47,14)));v,_=np.linalg.qr(rng.normal(size=(47,14)));self.delta=principal_delta(self.u,v).select([0,2,4])
        self.model=sha256(b'detached numeric chart fixture').hexdigest()
    def qual(self,**changes):
        args=dict(expected_generation=self.core.digest(),scope=HOME[0],context=HOME[1],model_pin=self.model);args.update(changes);return args
    def seal(self):return qualified_pack(self.core,self.delta,self.receipts,**self.qual())
    def read(self,r,receipts=None,**changes):return qualified_unpack(self.core,r,self.u,self.receipts if receipts is None else receipts,**self.qual(**changes))
    def test_unrelated_revision_requalifies_and_dependent_revision_refuses(self):
        raw=self.seal();g=self.core.digest();snap=self.core.snapshot();p=self.read(raw)
        self.assertEqual(self.core.snapshot(),snap)
        np.testing.assert_array_equal(p.project(np.eye(47),self.u),self.delta.project(np.eye(47),self.u))
        self.core.revise((report('obs-held-1','red','held-1',self.w.states['held-2'],1),),expected_digest=g)
        with self.assertRaises(ValueError):self.read(raw,expected_generation=g)
        np.testing.assert_array_equal(self.read(raw).a,p.a)
        self.core.revise((report('obs-held-0','red','held-0',self.w.states['held-3'],1),),expected_digest=self.core.digest())
        with self.assertRaises(ValueError):self.read(raw)
    def test_revocation_context_and_typed_source_refusals(self):
        raw=self.seal();g=self.core.digest()
        with self.assertRaises(ValueError):self.read(raw,context='other')
        with self.assertRaises(ValueError):self.read(raw,model_pin='0'*64)
        a=self.receipts[0];bad=(a[0],False,*a[2:])
        with self.assertRaises(ValueError):self.read(raw,(bad,*self.receipts[1:]))
        with self.assertRaises(ValueError):self.read(raw,self.receipts+(a,))
        self.assertEqual(self.core.digest(),g)
        self.core.revise(revocations=(a,),expected_digest=g)
        with self.assertRaises(ValueError):self.read(raw)
