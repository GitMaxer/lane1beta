import unittest,itertools
import numpy as np
from ..hkb.body import KnowledgeBody
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA
from ..purple_hkb_deep_law_jan01.models import freeze,SHAPE,CENTER
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_hkb_fast_tape_jan01.gate import TapeGate
from ..purple_hkb_fast_tape_jan01.law import admit
from .fixture import revisions
from .patch import Block,DirectPatchSpec,PatchSpec,slice_fit,infer_block,cal_gate,retention_proof

def oracle(matrices):
    cores=[]
    for i,m in enumerate(matrices):
        if i==0:cores.append(np.transpose(m[:,0,:],(0,1))[None,:,:])
        elif i==len(matrices)-1:cores.append(.4*np.transpose(m[:,:,0],(1,0))[:,:,None])
        else:cores.append(np.transpose(m,(1,0,2)))
    return freeze("tt",2,cores)
def support(x):return bytes(sum(1<<int(v)for v in np.unique(x[:,i]))for i in range(len(SHAPE)))
class MathTests(unittest.TestCase):
    def setUp(self):
        w=World(274401);self.w=w;self.x=np.array(list(itertools.product(*[range(n)for n in SHAPE])))
        self.base=oracle(w.oracle_matrices)
    def test_direct_single_slice_exact_outside_core_bytes(self):
        block=Block(((1,(1,)),));mask=block.mask(self.x);mats=[m.copy()for m in self.w.oracle_matrices]
        R=np.array([[0.,-1.],[1.,0.]]);mats[1][1]=R@mats[1][1];truth=oracle(mats).predict(self.x)
        patch,_=slice_fit(self.base,block,self.x[mask],truth[mask],1,support(self.x[mask]))
        self.assertIs(type(patch),DirectPatchSpec)
        self.assertTrue(all(x is y for i,(x,y)in enumerate(zip(self.base.blobs,patch.patched.blobs))if i!=1))
        self.assertTrue(np.array_equal(patch.predict(self.x)[~mask],self.base.predict(self.x)[~mask]))
        self.assertLess(np.max(np.abs(patch.predict(self.x)[mask]-truth[mask])),1e-7)
    def test_conditional_core_patch_exact_outside(self):
        block=Block(((0,(0,1)),(5,(1,))));mask=block.mask(self.x)
        mats=[m.copy()for m in self.w.oracle_matrices];R=np.array([[0.,-1.],[1.,0.]])
        mats[1]=np.einsum("ab,nbc->nac",R,mats[1]);truth=self.base.predict(self.x);truth[mask]=oracle(mats).predict(self.x)[mask]
        patch,_=slice_fit(self.base,block,self.x[mask],truth[mask],1,support(self.x[mask]))
        self.assertIs(type(patch),PatchSpec)
        self.assertTrue(np.array_equal(patch.predict(self.x)[~mask],self.base.predict(self.x)[~mask]))
        self.assertLess(np.max(np.abs(patch.predict(self.x)[mask]-truth[mask])),1e-7)
        chosen,metrics=infer_block(self.x,self.base.predict(self.x),self.x,truth)
        self.assertEqual(chosen,block);self.assertEqual(metrics["unchanged_inside"],0)
    def test_scope_and_unsupported_inside_abstain(self):
        b=Block(((1,(1,)),));mask=b.mask(self.x);scope=PatchSpec("scope-abstain",self.base,b,support(self.x[mask]))
        y=self.base.predict(self.x)
        self.assertTrue(np.all(np.isnan(scope.predict(self.x)[mask])))
        self.assertTrue(np.array_equal(scope.predict(self.x)[~mask],y[~mask]))
        self.assertTrue(cal_gate(scope,self.base,b,self.x,y,scope=True)["admitted"])

class ActualReceiptTests(unittest.TestCase):
    def test_exact_protected_receipt_proof_and_outside_revision_refused(self):
        w=World(274403);fit=[next(s for s in w.fit if s.cell[1]==1),next(s for s in w.fit if s.cell[1]!=1)]
        cal=[next(s for s in w.cal if s.cell[1]==1),next(s for s in w.cal if s.cell[1]!=1)]
        o=KnowledgeBody("local-proof-test",[i for s in fit+cal for i in s.ids],SCHEMA)
        w.install(o,fit,(0,1,2),"fit");w.install(o,cal,(0,1,2),"cal")
        PersistentAtlas.attach(o);g=TapeGate(o);root=g.tape.roots[0]
        data,groups=g.tape.arrays(8);fx,fy=data["fit"];cx,cy=data["validate"]
        base=oracle(w.oracle_matrices);err=np.abs(base.predict(cx)-cy);self.assertLess(err.max(),1e-7)
        law=admit(g.tape,8,base,float(err.mean()),float(err.max()),len(fx),len(cx),groups,
                  tuple(tuple(map(int,np.unique(fx[:,i])))for i in range(len(SHAPE))))
        block=Block(((1,(1,)),))
        g.transact(revisions(w,[fit[0]],"slice",1,0));self.assertFalse(law.current())
        proof,counts=retention_proof(g.tape,law,block,root);self.assertEqual(counts,{"fit":1,"cal":1})
        self.assertEqual(len(proof),32)
        with self.assertRaisesRegex(ValueError,"foreign or forged retention baseline"):
            retention_proof(g.tape,law,block,g.tape.roots[0])
        # Exact same values, new actual source Pin outside the domain:
        # semantic equivalence alone cannot establish old protected receipt.
        from ..hkb.bound_world import paired
        from ..purple_hkb_fast_tape_jan01.gate import Write
        s=fit[1]
        g.transact([Write(paired(s.tag+"-event-2","fit-"+grp,"fit",s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],
                                 place=("lab",s.context,s.time),revision=1),0)for grp in ("red","blue")])
        with self.assertRaisesRegex(ValueError,"protected|unrelated fit/cal source proof changed"):
            retention_proof(g.tape,law,block,root)

if __name__=="__main__":unittest.main()
