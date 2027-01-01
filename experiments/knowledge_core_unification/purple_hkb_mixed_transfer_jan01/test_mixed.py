import unittest
from dataclasses import replace
from hashlib import sha256
import numpy as np
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.bound_world import paired
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA
from ..purple_hkb_local_tt_jan01.test_patch import oracle
from ..purple_hkb_fast_tape_jan01.gate import TapeGate,Write,Revoke
from ..purple_hkb_fast_tape_jan01.law import rebind
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_hkb_transfer_prior_jan01.fixture import variant,authored
from ..purple_hkb_transfer_prior_jan01.prior import local_spec,admit_source,issue,source_data
from ..purple_hkb_patch_bank_jan01.bank import ALL,heap
from ..purple_hkb_packed_domains_jan01.domains import OWN,slot
from .library import make,reissue,ObjectLibrary
from .fixture import build_mixed,MAPS
from .gate import Gate,row_at
class MixedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def prior(seed):
            shared=World(seed).oracle_matrices;base=oracle(shared);laws=[];sources=[]
            for n in (0,2,6):
                w=World(seed+n);m=variant(w,shared,"related")
                fit=[authored(w,s,m,"related","fit")for s in w.fit[:64]];cal=[authored(w,s,m,"related","validate")for s in w.cal[:16]]
                o=KnowledgeBody(f"mixed-proof-{seed+n}",[i for s in fit+cal for i in s.ids],SCHEMA)
                w.install(o,fit,(0,1,2),f"w{seed+n}-fit");w.install(o,cal,(0,1,2),f"w{seed+n}-cal");PersistentAtlas.attach(o);g=TapeGate(o)
                fx,fy,cx,cy,_=source_data(g.tape);spec=base if n==0 else local_spec(base,1,fx,fy)[0]
                e=np.abs(spec.predict(cx)-cy);laws.append(admit_source(g.tape,spec,float(e.mean()),float(e.max())));sources.append((g,fit))
            return shared,issue(base,1,laws),laws,sources
        cls.fa,cls.pa,cls.la,cls.ba=prior(280401);cls.fb,cls.pb,cls.lb,cls.bb=prior(280411)
    def test_packed_source_identity_and_exact_library(self):
        lib=make((self.pa,self.pb));self.assertTrue(lib.current(0)and lib.current(1))
        for i,p in enumerate((self.pa,self.pb)):np.testing.assert_array_equal(lib.base(i).predict(ALL),p.base.predict(ALL))
        seen={id(t)for t in lib.tapes};self.assertLess(heap(lib,seen.copy()),heap(ObjectLibrary((self.pa,self.pb)),seen.copy()))
        clone=replace(lib,payload=bytes(bytearray(lib.payload)));clone=replace(clone,digest=sha256(clone.packed()).digest())
        self.assertFalse(clone.intact())
        from .gate import upper32
        for v in (1e-6,9.9999e-7,.000123456789,1e-12):self.assertGreaterEqual(upper32(v),v)
    def test_actual_mixed_prior_conflict_local_and_bypass(self):
        b=build_mixed(280421,self.fa,self.fb,MAPS[0]);lib=make((self.pa,self.pb))
        # Source structural library is not a target capability. An actual
        # owner with guard/cal only has no target fit and must refuse.
        empty=Gate(b.guard,b.gate,lib)
        with self.assertRaisesRegex(ValueError,"target fit"):empty.admit()
        self.assertTrue(np.all(np.isnan(empty.predictions(ALL))))
        with self.assertRaisesRegex(ValueError,"not independent"):Gate(b.gate,b.gate,lib)
        g=Gate(b.gate,b.guard,lib);m=g.admit();self.assertTrue(m["admitted"]);self.assertLessEqual(m["heap"],4096)
        a=[i for i in g.active()if row_at(g.state.table,i)[1]==0];other=[i for i in g.active()if row_at(g.state.table,i)[1]==1]
        self.assertTrue(a and other);self.assertEqual(set(a+other),{i for i,v in enumerate(MAPS[0])if v in ("A","B")})
        before=g.state.handles;pred=g.predictions(ALL);sg,fit=self.ba[0];s=fit[0]
        sg.transact([Write(paired("mixed-test-competitor","w280401-fit-"+z,"fit",s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],
                                  place=("lab",s.context,s.time)),None)for z in ("red","blue")])
        self.assertFalse(lib.current(0));self.assertTrue(lib.current(1))
        self.assertTrue(all(not before[i].current()for i in a))
        # Equal-content table replacement is not an issued State.
        issued=g.state;g.state=replace(issued,table=bytes(bytearray(issued.table)))
        self.assertFalse(g.current());self.assertTrue(np.all(np.isnan(g.predictions(ALL))))
        g.state=issued;self.assertTrue(g.current());self.assertTrue(all(before[i].current()for i in other))
        np.testing.assert_array_equal(g.predictions(ALL[np.isin(OWN,other)]),pred[np.isin(OWN,other)])
        g.invalidate_sources();sg.transact([Revoke(_receipt(sg.owner._active["mixed-test-competitor.w280401-fit-"+z][0]))for z in ("red","blue")])
        self.assertFalse(lib.current(0));new=issue(self.pa.base,1,[rebind(l)for l in self.la]);indices=g.replace_prior(0,new);g.admit(indices,{i:0 for i in indices})
        np.testing.assert_array_equal(g.predictions(ALL),pred);self.assertTrue(all(g.state.handles[i]is before[i]for i in other))
        self.assertTrue(all(not before[i].current()for i in a))
        # Equal-content table replacement is not an issued State.
        issued=g.state;g.state=replace(issued,table=bytes(bytearray(issued.table)))
        self.assertFalse(g.current());self.assertTrue(np.all(np.isnan(g.predictions(ALL))))
        g.state=issued;self.assertTrue(g.current())
        # Restore class prior for any later independent tests.
        type(self).pa=new;type(self).la=[rebind(l)for l in self.la]
        # Actual target source update bypasses mixed wrapper: all handles close.
        s=b.fit[0];sid=s.tag+"-event-2.w280421-fit-red";b.gate.transact([Revoke(_receipt(b.gate.owner._active[sid][0]))])
        self.assertFalse(g.current());self.assertTrue(np.all(np.isnan(g.predictions(ALL))))
if __name__=="__main__":unittest.main()
