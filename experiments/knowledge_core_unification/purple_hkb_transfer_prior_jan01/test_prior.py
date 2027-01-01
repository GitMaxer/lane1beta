import unittest
from dataclasses import replace
import numpy as np
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA
from ..purple_hkb_local_tt_jan01.test_patch import oracle
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.bound_world import paired
from ..purple_hkb_fast_tape_jan01.gate import TapeGate,Write,Revoke
from ..purple_hkb_fast_tape_jan01.law import rebind
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from .fixture import variant,alpha,authored,metadata_choose
from .prior import local_spec,admit_source,issue,Operator,source_data
from .target import qualify,Capability,ExactMemo
class TransferTests(unittest.TestCase):
    def test_related_frozen_core_exact_mismatched_refuses(self):
        w=World(279401);q=World(279403);r=World(279407)
        a=oracle(w.oracle_matrices);b=oracle(r.oracle_matrices)
        matrices=variant(q,w.oracle_matrices,"related")
        x=np.array([s.cell for s in q.fit[:64]]);y=np.array([alpha(q,c,matrices,"related")for c in x])
        s,cost=local_spec(a,1,x,y);bad,badcost=local_spec(b,1,x,y)
        z=np.array([v.cell for v in q.cal]);truth=np.array([alpha(q,c,matrices,"related")for c in z])
        self.assertEqual(cost,badcost);self.assertLess(np.max(np.abs(s.predict(z)-truth)),1e-6)
        self.assertGreater(np.mean(np.abs(bad.predict(z)-truth)),.01)
        self.assertTrue(all(v is u for i,(v,u)in enumerate(zip(a.blobs,s.blobs))if i!=1))
    def test_exact_memo_isolated_addresses_never_interpolates(self):
        x=np.array([[0,1,2,3,0,1],[1,2,3,0,1,0]])
        y=np.array([.31,.72]);keys=np.ravel_multi_index(x.T,(4,4,4,4,4,2)).astype("<u2").tobytes()
        m=ExactMemo(keys,y.astype("<f8").tobytes());np.testing.assert_array_equal(m.predict(x),y)
        z=x.copy();z[:,2]=(z[:,2]+1)%4;self.assertTrue(np.all(np.isnan(m.predict(z))))
    def test_selection_does_not_depend_on_source_values(self):
        w=World(279409);a=metadata_choose(w.seed,w.fit+w.cal,(8,16,16))
        changed=[replace(s,states=())for s in w.fit+w.cal]
        b=metadata_choose(w.seed,changed,(8,16,16))
        self.assertEqual([[s.cell for s in v]for v in a],[[s.cell for s in v]for v in b])
    def test_actual_prior_conflict_aba_and_absent_target_rejection(self):
        seeds=(279411,279413,279417);shared=World(seeds[0]).oracle_matrices;base=oracle(shared)
        laws=[];sources=[]
        for i,seed in enumerate(seeds):
            w=World(seed);m=variant(w,shared,"related")
            fit=[authored(w,s,m,"related","fit")for s in w.fit[:64]]
            cal=[authored(w,s,m,"related","validate")for s in w.cal[:16]]
            o=KnowledgeBody(f"prior-proof-{seed}",[v for s in fit+cal for v in s.ids],SCHEMA)
            w.install(o,fit,(0,1,2),f"w{seed}-fit");w.install(o,cal,(0,1,2),f"w{seed}-cal")
            PersistentAtlas.attach(o);g=TapeGate(o);fx,fy,cx,cy,_=source_data(g.tape)
            spec=base if i==0 else local_spec(base,1,fx,fy)[0]
            e=np.abs(spec.predict(cx)-cy);l=admit_source(g.tape,spec,float(e.mean()),float(e.max()))
            laws.append(l);sources.append((g,fit))
        prior=issue(base,1,laws);self.assertTrue(prior.current())
        # A rehash or copied model identity cannot forge a source-issued
        # prior capability even with the same numerical base.
        from hashlib import sha256
        clone=replace(base,blobs=tuple(bytes(bytearray(v))for v in base.blobs))
        forged=replace(prior,base=clone);forged=replace(forged,digest=sha256(forged.packed()).digest())
        self.assertFalse(forged.current())
        op=Operator(prior,base.blobs[1])
        with self.assertRaisesRegex(ValueError,"required"):qualify(op,None,None)
        with self.assertRaisesRegex(ValueError,"overlap"):qualify(op,sources[0][0].tape,sources[1][0].tape)
        g,fit=sources[0];s=fit[0];prefix=f"w{seeds[0]}-fit";roots=g.tape.roots_for(8)
        g.transact([Write(paired("prior-test-competitor",prefix+"-"+z,"fit",s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],
                                  place=("lab",s.context,s.time)),None)for z in ("red","blue")])
        self.assertFalse(prior.current())
        g.transact([Revoke(_receipt(g.owner._active["prior-test-competitor."+prefix+"-"+z][0]))for z in ("red","blue")])
        self.assertEqual(g.tape.roots_for(8)[:2],roots[:2]);self.assertFalse(prior.current())
        new=issue(base,1,[rebind(l)for l in laws]);self.assertTrue(new.current());self.assertNotEqual(prior.digest,new.digest)
if __name__=="__main__":unittest.main()
