import unittest
import numpy as np
from hashlib import sha256
from .test_factorized_relation_atlas import rec
from .factorized_relation_atlas import DenseAtlas,HybridMaskedAtlas,exact_candidate_equal
from .relation_atlas_wire import pack_numeric_atlas,restore_numeric_atlas

class RelationWireTests(unittest.TestCase):
    def test_exact_cold_both_payloads_and_revision(self):
        rng=np.random.default_rng(42);r=[rec(u,c,tuple(rng.normal(size=8)))for u in range(10)for c in 'ABCDE'if not(u==0 and c=='C')]
        for model in (HybridMaskedAtlas(r),HybridMaskedAtlas(r,hybrid=False),DenseAtlas(r),DenseAtlas(r,budget=150)):
            cap=pack_numeric_atlas(model);self.assertEqual(cap.payload_bytes,model.model_bytes);self.assertEqual(len(cap.wire),cap.payload_bytes+cap.manifest_bytes);self.assertFalse(cap.execution_permitted)
            cold=restore_numeric_atlas(cap.wire,cap.sha)
            for a in model.contexts:
                for b in model.contexts:
                    if a!=b:self.assertTrue(exact_candidate_equal(cold.query(a,b),model.query(a,b)))
            self.assertEqual(pack_numeric_atlas(cold),cap)
            if type(model)is HybridMaskedAtlas:
                old=r[0];co=list(old.coordinate);co[0]+=0.125;new=rec(old.actor,old.context,tuple(co));cold.revise_value(old,new);model.revise_value(old,new)
                self.assertEqual(pack_numeric_atlas(cold),pack_numeric_atlas(model))
    def test_wrong_digest_truncation_noncanonical(self):
        r=[rec(0,'A',(1.,)),rec(0,'B',(2.,))];cap=pack_numeric_atlas(HybridMaskedAtlas(r))
        with self.assertRaises(ValueError):restore_numeric_atlas(cap.wire,'0'*64)
        w=cap.wire+b'X'
        with self.assertRaises(ValueError):restore_numeric_atlas(w,sha256(w).hexdigest())
        w=cap.wire[:-1]
        with self.assertRaises(ValueError):restore_numeric_atlas(w,sha256(w).hexdigest())
