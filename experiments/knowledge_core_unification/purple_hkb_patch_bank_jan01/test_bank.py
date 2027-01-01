import unittest
from dataclasses import replace
import numpy as np
from ..purple_hkb_deep_law_jan01.histories import World
from ..purple_hkb_local_tt_jan01.test_patch import oracle
from ..purple_hkb_local_tt_jan01.patch import Block
from .bank import ALL,Edit,Bank,fit_edit,compact,compact_prefix,levels,evaluate,mask_array,compare,rebind_bank
from .bench import STAGES,alpha
class BankTests(unittest.TestCase):
    def setUp(self):
        self.w=World(275401);self.base=oracle(self.w.oracle_matrices);self.y=self.base.predict(ALL)
    def stage(self,bank,i):
        b=STAGES[i];m=b.mask(ALL);y=np.array([alpha(self.w,x,i)for x in ALL[m]])
        e,_=fit_edit(bank.base,b,ALL[m],y,1)
        return Bank(bank.base,bank.edits+(e,)),m,y
    def test_disjoint_overlap_bits_and_flat_ownership(self):
        p=Bank(self.base,());q,m,y=self.stage(p,0)
        np.testing.assert_array_equal(q.predict(ALL)[~m],p.predict(ALL)[~m])
        np.testing.assert_allclose(q.predict(ALL)[m],y,atol=1e-7)
        r,n,y=self.stage(q,1);np.testing.assert_array_equal(r.predict(ALL)[~n],q.predict(ALL)[~n])
        np.testing.assert_array_equal(compact(r).predict(ALL),r.predict(ALL))
        s,k,y=self.stage(r,2);np.testing.assert_array_equal(s.predict(ALL)[~k],r.predict(ALL)[~k])
        np.testing.assert_allclose(s.predict(ALL)[k],y,atol=1e-7)
        self.assertIsNone(compact(s));sc=compact_prefix(s);self.assertEqual(len(sc.edits),1);np.testing.assert_array_equal(sc.predict(ALL),s.predict(ALL));self.assertEqual(sum(mask_array(x).sum()for x in s.masks()),len(ALL))
        self.assertTrue(all(e.axis==1 for e in s.edits));self.assertIs(s.base,self.base)
    def test_scope_and_exact_memo_do_not_revive_unknowns(self):
        p,m,_=self.stage(Bank(self.base,()),0);b=STAGES[3]
        q=Bank(p.base,p.edits+(Edit(levels(b),-1,b""),));mask=b.mask(ALL)
        self.assertTrue(np.all(np.isnan(q.predict(ALL)[mask])))
        np.testing.assert_array_equal(q.predict(ALL)[~mask],p.predict(ALL)[~mask])
        r,n,y=self.stage(q,2);self.assertTrue(np.all(np.isnan(r.predict(ALL)[mask])))
        self.assertEqual(len(r.edits),3);comp=compact_prefix(r);self.assertEqual(len(comp.edits),2);np.testing.assert_array_equal(comp.predict(ALL),r.predict(ALL))
    def test_missing_local_fit_level_refuses(self):
        b=STAGES[0];m=b.mask(ALL)&(ALL[:,3]!=2)
        y=np.array([alpha(self.w,x,0)for x in ALL[m]])
        e,_=fit_edit(self.base,b,ALL[m],y,1);self.assertTrue(e.support)
        bank=Bank(self.base,(e,));unsupported=b.mask(ALL)&(ALL[:,3]==2)
        self.assertTrue(np.all(np.isnan(bank.predict(ALL)[unsupported])))
        self.assertIsNone(compact(bank))
    def test_shadowed_edit_removed(self):
        p,m,_=self.stage(Bank(self.base,()),0)
        q,m,_=self.stage(p,0)
        self.assertFalse(any(q.masks()[1]))
        r=q.certify(None);self.assertEqual(len(r.edits),1)
        self.assertTrue(r.check_receipts(None))
        self.assertFalse(replace(r,base_receipt=b"x"*32).check_receipts(None))
class ReceiptTests(unittest.TestCase):
    def test_equal_value_receipt_revision_scope_rebind_and_outside_refusal(self):
        from ..hkb.body import KnowledgeBody
        from ..hkb.bound_world import paired
        from ..purple_hkb_deep_law_jan01.histories import SCHEMA
        from ..purple_hkb_fast_tape_jan01.gate import TapeGate,Write
        from ..purple_hkb_fast_tape_jan01.law import admit
        from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
        w=World(275403);fit=[next(s for s in w.fit if s.cell[1]==0),next(s for s in w.fit if s.cell[1]!=0)]
        cal=[next(s for s in w.cal if s.cell[1]==0),next(s for s in w.cal if s.cell[1]!=0)]
        o=KnowledgeBody("bank-source-proof",[i for s in fit+cal for i in s.ids],SCHEMA)
        w.install(o,fit,(0,1,2),"fit");w.install(o,cal,(0,1,2),"cal")
        PersistentAtlas.attach(o);g=TapeGate(o);root=g.tape.roots[0]
        data,groups=g.tape.arrays(8);fx,fy=data["fit"];cx,cy=data["validate"]
        base=Bank(oracle(w.oracle_matrices),(Edit(levels(STAGES[0]),-1,b""),)).certify(root)
        support=tuple(tuple(map(int,np.unique(fx[:,i])))for i in range(fx.shape[1]))
        cv=base.predict(cx);fv=base.predict(fx);m=np.isfinite(cv);err=np.abs(cv[m]-cy[m])
        law=admit(g.tape,8,base,float(err.mean()),float(err.max()),int(np.isfinite(fv).sum()),int(m.sum()),groups,support)
        s=fit[1]
        g.transact([Write(paired(s.tag+"-event-2","fit-"+grp,"fit",s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],
                                 place=("lab",s.context,s.time),revision=1),0)for grp in ("red","blue")])
        self.assertFalse(law.current());self.assertTrue(law.intact())
        with self.assertRaisesRegex(ValueError,"outside source changed"):compare(g.tape,law,STAGES[0],root,w.seed)
        rebound=rebind_bank(law,root);self.assertTrue(rebound.current());self.assertFalse(law.current())
        self.assertIs(rebound.spec.base,base.base);self.assertNotEqual(rebound.spec.base_receipt,base.base_receipt)
        with self.assertRaisesRegex(ValueError,"not exact semantic ABA"):rebind_bank(law,g.tape.roots[0])
        self.assertTrue(np.array_equal(rebound.spec.predict(cx),cv,equal_nan=True))

class ExactExceptionTests(unittest.TestCase):
    def test_acquired_fact_beats_scope_then_tombstone(self):
        from ..hkb.bound_world import paired
        from ..hkb.hybrid_pages import HybridMemory
        from ..purple_hkb_deep_law_jan01.histories import SCHEMA,request
        from ..purple_hkb_fast_tape_jan01.law import predict,HistoryIndex,admit
        from ..purple_hkb_fast_tape_jan01.gate import TapeGate
        from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
        from ..hkb.body import KnowledgeBody
        w=World(275407)
        fit=[next(s for s in w.fit if s.cell[1]==1),next(s for s in w.fit if s.cell[1]!=1)]
        cal=[next(s for s in w.cal if s.cell[1]==1),next(s for s in w.cal if s.cell[1]!=1)]
        o=KnowledgeBody("scope-exception-law",[i for s in fit+cal for i in s.ids],SCHEMA)
        w.install(o,fit,(0,1,2),"fit");w.install(o,cal,(0,1,2),"cal")
        PersistentAtlas.attach(o);g=TapeGate(o);root=g.tape.roots[0]
        data,groups=g.tape.arrays(8);fx,fy=data["fit"];cx,cy=data["validate"]
        base=Bank(oracle(w.oracle_matrices),(Edit(levels(STAGES[3]),-1,b""),)).certify(root)
        # Full categorical support for this focused synthetic oracle, no
        # model fitting or generalized claim from tiny corpus.
        support=tuple(tuple(range(n))for n in (4,4,4,4,4,2))
        cv=base.predict(cx);fv=base.predict(fx);m=np.isfinite(cv);err=np.abs(cv[m]-cy[m])
        law=admit(g.tape,8,base,float(err.mean()),float(err.max()),int(np.isfinite(fv).sum()),int(m.sum()),groups,support)
        s=next(s for s in w.held if s.cell[1]==1);p=KnowledgeBody("scope-prefix",s.ids,SCHEMA)
        w.install(p,[s],(0,1),"held-prefix");memory=HybridMemory.acquire(p,tuple(SCHEMA),width=256,seed=w.seed)
        req=request(s);before=predict(memory,req,8,law,HistoryIndex.issue(p))
        self.assertEqual(before.status,"law_outside_domain")
        receipts=[p.write(paired(s.tag+"-exception","held-new-"+grp,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],
                  place=("lab",s.context,s.time))).receipt for grp in ("red","blue")]
        memory=memory.refresh();fact=predict(memory,req,8,law,HistoryIndex.issue(p))
        self.assertEqual(fact.status,"observed_fact");self.assertFalse(fact.execution_permitted)
        for r in receipts:p.revoke(r)
        gone=predict(memory.refresh(),req,8,law,HistoryIndex.issue(p))
        self.assertNotEqual(gone.status,"hypothesis");self.assertIsNone(gone.weights)
if __name__=="__main__":unittest.main()
