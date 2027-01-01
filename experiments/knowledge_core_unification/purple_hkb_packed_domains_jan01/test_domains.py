import unittest
from dataclasses import replace
import numpy as np
from ..hkb.body import KnowledgeBody,_receipt
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA
from ..purple_hkb_local_tt_jan01.test_patch import oracle
from ..purple_hkb_patch_bank_jan01.bank import Bank,Edit,ALL,fit_edit,levels,heap
from ..purple_hkb_fast_tape_jan01.law import admit
from ..purple_hkb_fast_tape_jan01.gate import TapeGate,Revoke
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_hkb_active_calibration_jan01.fixture import pool_addresses,author,acquisition
from .packed import PackedBank
from .domains import DomainGate,DOMAINS,slot,stamps
class PackedTests(unittest.TestCase):
    def test_roundtrip_exact_no_duplicate_bank(self):
        w=World(278401);base=oracle(w.oracle_matrices);y=base.predict(ALL)
        es=[]
        for i,b in enumerate(DOMAINS[:5]):
            if i==2:es.append(Edit(levels(b),-1,b""));continue
            m=b.mask(ALL);e,_=fit_edit(base,b,ALL[m],y[m],1);es.append(e)
        bank=Bank(base,tuple(es)).certify(None);packed=PackedBank.from_bank(bank)
        self.assertIs(packed.base,base);self.assertEqual(packed.bank(),bank)
        np.testing.assert_array_equal(packed.predict(ALL),bank.predict(ALL));self.assertTrue(packed.check_receipts(None))
        self.assertLess(heap(packed),heap(bank))
        with self.assertRaisesRegex(ValueError,"trailing"):replace(packed,records=packed.records+b"x").bank()
class ActualDomainTests(unittest.TestCase):
    def fixture(self):
        w=World(278403);counts=[]
        for i,b in enumerate(DOMAINS):
            f=[s for s in w.fit if b.contains(s.cell)];c=[s for s in w.cal if b.contains(s.cell)]
            if len(f)>=24 and len(c)>=12:counts.append((i,f,c))
        (i,f,c),(j,ff,cc)=counts[:2];fit=f+ff;cal=c+cc
        pool=pool_addresses(w.seed,{s.cell for s in w.fit+w.cal+w.held})
        a=next(a for a in pool["fit"]if DOMAINS[i].contains(a.cell))
        extra=author(w,a,DOMAINS[j],"structured") # outside drift, true old law
        o=KnowledgeBody("domain-local-test",[k for s in fit+cal+[extra]for k in s.ids],SCHEMA)
        w.install(o,fit,(0,1,2),"fit");w.install(o,cal,(0,1,2),"cal");PersistentAtlas.attach(o);g=TapeGate(o)
        data,groups=g.tape.arrays(8);fx,fy=data["fit"];cx,cy=data["validate"];base=oracle(w.oracle_matrices);err=np.abs(base.predict(cx)-cy)
        l=admit(g.tape,8,base,float(err.mean()),float(err.max()),len(fx),len(cx),groups,
                tuple(tuple(map(int,np.unique(fx[:,k])))for k in range(fx.shape[1])))
        return w,g,DomainGate(g,l),i,j,extra
    def test_exact_unaffected_handle_and_source_ABA(self):
        w,g,d,i,j,extra=self.fixture();hi=d.state.handles[i];hj=d.state.handles[j];self.assertTrue(hi.current()and hj.current())
        proofs=stamps(g.tape);ops=acquisition([extra]);d.transact(ops)
        self.assertFalse(hi.current());self.assertIs(d.state.handles[j],hj);self.assertTrue(hj.current())
        receipts=[Revoke(_receipt(g.owner._active[sid][0]))for sid in sorted(g.owner._active)if sid.startswith(extra.tag+"-event-")]
        d.transact(receipts);self.assertEqual(stamps(g.tape),proofs);self.assertFalse(hi.current()) # ABA cannot auto-return
        d.update(DOMAINS[i],w.seed);self.assertTrue(d.state.handles[i].current());self.assertIsNot(hi,d.state.handles[i]);self.assertFalse(hi.current())
        self.assertIs(d.state.handles[j],hj);self.assertTrue(hj.current());self.assertLessEqual(d.size(),4096)
    def test_oversize_exact_candidate_keeps_unaffected_handle(self):
        from ..purple_hkb_patch_bank_jan01.bank import ids
        w,g,d,i,j,extra=self.fixture();hj=d.state.handles[j];d.transact(acquisition([extra]))
        # Intentionally bloated exact-output control, not a learned memo:
        # tests cap rejection even if candidate would be mathematically exact.
        b=DOMAINS[i];x=ALL[b.mask(ALL)];base=d.state.model.base
        memo=np.zeros(len(x),dtype=[("key","<u2"),("value","<f8")]);memo["key"]=ids(x);memo["value"]=base.predict(x)
        candidate=PackedBank.from_bank(Bank(base,(Edit(levels(b),-2,memo.tobytes()),)),proved=False)
        data,_=g.tape.arrays(8);state,metric=d.candidate_state(candidate,data,[i])
        self.assertIsNone(state);self.assertEqual(metric["reason"],"hard cap");self.assertGreater(metric["retained_heap"],4096)
        self.assertIs(d.state.handles[j],hj);self.assertTrue(hj.current());self.assertIsNone(d.state.handles[i])
        d.update(b,w.seed);self.assertIs(d.state.handles[j],hj);self.assertTrue(d.state.handles[i].current())
    def test_bypass_fails_closed(self):
        w,g,d,i,j,extra=self.fixture();h=d.state.handles[j];self.assertTrue(h.current())
        g.transact(acquisition([extra])) # bypass actual authorized wrapper
        self.assertFalse(d.current());self.assertFalse(h.current());self.assertTrue(np.all(np.isnan(d.predict(ALL))))
if __name__=="__main__":unittest.main()
