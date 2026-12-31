import unittest,numpy as np
from .context_effect_memory import ContextEffectMemory,observe
class ContextMemoryTests(unittest.TestCase):
    def test_selective_withdrawal(self):
        a=np.eye(8);c=a[0];o=observe('a','1'*64,c,[a[1]],[1.,0.,0.],width=8);p=observe('b','2'*64,c,[a[2]],[-1.,0.,0.],width=8)
        m=ContextEffectMemory((o,p),'a'*64,width=8,support=.8,margin=.05)
        old=m.query(c,a[1],expected=m.pin(),expected_encoder='a'*64);other=m.query(c,a[2],expected=m.pin(),expected_encoder='a'*64)
        self.assertIsNotNone(old);self.assertIsNotNone(other)
        r=m.retire('a','1'*64,expected=m.pin());self.assertTrue(r['compensation_applied']);self.assertLess(r['protected_error'],1e-12)
        self.assertIsNone(m.query(c,a[1],expected=m.pin(),expected_encoder='a'*64))
        self.assertIsNone(m.resolve(other,c,a[2],expected=m.pin(),expected_encoder='a'*64,expected_receipt=other.digest()))
        new=m.query(c,a[2],expected=m.pin(),expected_encoder='a'*64);self.assertTrue(np.allclose(other.vector,new.vector,atol=1e-12,rtol=0))
    def test_same_cue_collision_cannot_compensate(self):
        x=np.eye(8);a=observe('a','1'*64,x[0],[x[1]],[1.,0.,0.],width=8);b=observe('b','2'*64,x[0],[x[2]],[3.,0.,0.],width=8)
        m=ContextEffectMemory((a,b),'a'*64,width=8,mode='cue')
        d=m.retire('a','1'*64,expected=m.pin());self.assertFalse(d['compensation_applied']);self.assertEqual(d['protected_error'],0.)
