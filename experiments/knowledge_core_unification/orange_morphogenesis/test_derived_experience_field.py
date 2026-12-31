import numpy as np
import unittest
from .derived_experience_field import DerivedExperienceField
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..hkb.relation_example import event
from ..global_merge.experience_core import ExperienceCore

def fixture():
    rng=np.random.default_rng(42);body=KnowledgeBody('derived-test',[f'x{i}' for i in range(10)]+['sensor'],{'motion':('prior','future')},deep_limit=4096);core=ExperienceCore(body,'derived-test',scope='motion')
    def packet(i,group=None,scope='motion'):
        a=rng.uniform(-.4,.4,47);b=np.roll(a,1)
        def enc(a):return {LABELS[j]:[max(-float(z),0),1-abs(float(z)),max(float(z),0)] for j,z in enumerate(a)}
        return event(f'x{i}',group or f'g{i}',f'x{i}','motion','sensor',partition='fit' if i<6 else 'validate',scope=scope,context='window',before=enc(a),after=enc(b),before_levels={k:0 for k in enc(a)},after_levels={k:0 for k in enc(b)})
    receipts=tuple(c.receipt for c in core.revise(tuple(packet(i) for i in range(8)),expected_digest=core.digest()));return core,receipts,packet

def build(core,r):return DerivedExperienceField(core,r,expected_generation=core.digest(),scope='motion',context='window',predicate='motion')

class DerivedFieldTest(unittest.TestCase):
 def test_derived_current_and_revoke(self):
    core,r,packet=fixture();x=np.arange(47)/50;f=build(core,r);z=f.predict(core,x,expected_generation=core.digest());g=build(core,r[::-1]);assert f.model_pin==g.model_pin;np.testing.assert_array_equal(g.predict(core,x,expected_generation=core.digest()),z);assert f.calibrated_pin==g.calibrated_pin;np.testing.assert_array_equal(g.predict_calibrated(core,x,expected_generation=core.digest()),f.predict_calibrated(core,x,expected_generation=core.digest()));assert f.calibrated_loss<=f.cal_loss+1e-14
    core.revise((packet(8),),expected_digest=core.digest())
    with self.assertRaises(ValueError):f.predict(core,x,expected_generation=core.digest())
    with self.assertRaises(ValueError):f.predict_calibrated(core,x,expected_generation=core.digest())
    h=build(core,r);assert h.model_pin==f.model_pin;np.testing.assert_array_equal(h.predict(core,x,expected_generation=core.digest()),z)
    core.revise(revocations=(r[0],),expected_digest=core.digest())
    with self.assertRaises(ValueError):build(core,r)
    with self.assertRaises(ValueError):h.predict(core,x,expected_generation=core.digest())
    updated=build(core,r[1:]);assert updated.model_pin!=h.model_pin
    with self.assertRaises(ValueError):updated.predict(core,np.ones(47)*2,expected_generation=core.digest())

 def test_duplicate_and_foreign(self):
    c,r,p=fixture();f=build(c,r);other=ExperienceCore.restore(c.snapshot())
    with self.assertRaises(ValueError):f.predict(other,np.zeros(47),expected_generation=other.digest())
    with self.assertRaises(ValueError):build(c,r+(r[0],))
    f.close()
    with self.assertRaises(ValueError):f.predict(c,np.zeros(47),expected_generation=c.digest())
