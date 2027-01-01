import unittest,numpy as np
from ..purple_hkb_deep_law_jan01.models import Spec,SHAPE,design,tt_shapes
from .wire_projection import WireOperator,scope_grid
from .branch_checkpoint import model_wire,model_load,prepare
from .dormant import Dormant

class BranchCheckpointTests(unittest.TestCase):
    def test_exact_finite_full_models(self):
        x=scope_grid(SHAPE,tuple(tuple(range(n))for n in SHAPE));rng=np.random.default_rng(411)
        n=design(x[:1],SHAPE,2).shape[1]
        for model in (Spec('rule',SHAPE,2,(rng.normal(0,.01,n).astype('<f8').tobytes(),)),Spec('tt',SHAPE,2,tuple(rng.normal(0,.05,s).astype('<f8').tobytes()for s in tt_shapes(SHAPE,2)))):
            wire=model_wire(model);loaded=model_load(wire)
            self.assertEqual(model.packed(),loaded.packed());self.assertEqual(model.predict(x).tobytes(),loaded.predict(x).tobytes())
            v=wire|{'blobs':[b+'00'for b in wire['blobs']]};self.assertRaises(ValueError,model_load,v)
    def test_valid_rank_zero_memo_and_bounded_cp(self):
        x=np.array([[0,0,0,0,0,0],[1,1,1,1,1,1]],dtype='<u1');y=np.array([.3,.7],dtype='<f8');m=Spec('memo',SHAPE,0,(x.tobytes(),y.tobytes()));self.assertEqual(model_load(model_wire(m)).predict(x).tobytes(),m.predict(x).tobytes())
        cp=Spec('cp',SHAPE,12,tuple(np.full((n,12),.05,dtype='<f8').tobytes()for n in SHAPE));self.assertEqual(model_load(model_wire(cp)).predict(x).tobytes(),cp.predict(x).tobytes())
        self.assertRaises(ValueError,model_load,model_wire(m)|{'rank':1})
    def test_scope_and_tamper(self):
        scope=((3,),)+tuple(tuple(range(n))for n in SHAPE[1:]);x=scope_grid(SHAPE,scope);n=design(x[:1],SHAPE,2).shape[1]
        s=Spec('rule',SHAPE,2,(np.arange(n,dtype='<f8')/10000,));s=Spec(s.family,s.shape,s.rank,(s.blobs[0].tobytes(),))
        p=WireOperator.from_spec(s,scope);w=model_wire(p);q=model_load(w);self.assertEqual(q.raw,p.raw)
        self.assertEqual(q.predict(x).tobytes(),s.predict(x).tobytes());bad=bytearray(q.raw);bad[-1]^=16
        self.assertRaises(ValueError,model_load,{'kind':'scope','raw':bytes(bad).hex()})
        x[0,0]=2;self.assertRaises(ValueError,q.predict,x)
    def test_dormant_inert_and_bad_external_pin(self):
        d=Dormant(None,17,None,b'{}');self.assertFalse(d.current());self.assertTrue(d.retired)
        self.assertRaises(ValueError,d.requalify);self.assertFalse(d.advance(None,None)['source_replayed']);self.assertRaises(ValueError,prepare,b'{}',expected_sha256='0'*64)
if __name__=='__main__':unittest.main()
