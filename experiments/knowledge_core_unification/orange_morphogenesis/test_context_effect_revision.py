import unittest,numpy as np
from .context_effect_memory import observe,ContextEffectMemory
from .context_effect_revision import revise
class ContextRevisionTests(unittest.TestCase):
    def test_selective_correction(self):
        a=np.eye(8);c=a[0];o=observe('a','1'*64,c,[a[1]],[1.,0.,0.],width=8);p=observe('b','2'*64,c,[a[2]],[-1.,0.,0.],width=8)
        m=ContextEffectMemory((o,p),'a'*64,width=8);old=m.query(c,a[1],expected=m.pin(),expected_encoder='a'*64);other=m.query(c,a[2],expected=m.pin(),expected_encoder='a'*64)
        r=observe('a','3'*64,c,[a[1]],[2.,0.,0.],width=8)
        t=revise(m,'a','1'*64,r,expected=m.pin(),observed=((old,c,a[1]),(other,c,a[2])))
        self.assertTrue(t['corrected']);self.assertLess(t['after_error'],1e-12);self.assertLess(t['protected_error'],1e-12)
        self.assertIsNone(m.resolve(old,c,a[1],expected=m.pin(),expected_encoder='a'*64,expected_receipt=old.digest()))
        new=m.query(c,a[1],expected=m.pin(),expected_encoder='a'*64);self.assertTrue(np.allclose(new.vector,r.effect))
        protected=m.query(c,a[2],expected=m.pin(),expected_encoder='a'*64);self.assertTrue(np.allclose(protected.vector,other.vector))
    def test_collision_withdraws_not_overwrites(self):
        a=np.eye(8);c=a[0];o=observe('a','1'*64,c,[a[1]],[1.,0.,0.],width=8);p=observe('b','2'*64,c,[a[2]],[-1.,0.,0.],width=8)
        m=ContextEffectMemory((o,p),'a'*64,width=8,mode='cue')
        new=observe('a','3'*64,c,[a[1]],[2.,0.,0.],width=8)
        r=revise(m,'a','1'*64,new,expected=m.pin());self.assertTrue(r['source_withdrawn']);self.assertIsNone(m.query(c,a[1],expected=m.pin(),expected_encoder='a'*64))
