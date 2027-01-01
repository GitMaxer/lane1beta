import unittest
from dataclasses import replace
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.bound_world import paired
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA
from ..purple_hkb_local_tt_jan01.test_patch import oracle
from ..purple_hkb_fast_tape_jan01.law import admit
from ..purple_hkb_fast_tape_jan01.gate import TapeGate,Write
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from .fixture import *
from .certificate import prepare,certify

class SelectionTests(unittest.TestCase):
    def test_metadata_only_independent_equal_budget(self):
        w=World(277201);fit=[s.cell for s in w.fit];cal=[s.cell for s in w.cal]
        b,stat=select_domain(fit,cal);self.assertEqual(stat["fit_count"],24);self.assertEqual(stat["cal_count"],7)
        occupied={s.cell for s in w.fit+w.cal+w.held};p=pool_addresses(w.seed,occupied)
        a=select_addresses(p,fit,cal,b,"targeted");r=select_addresses(p,fit,cal,b,"passive")
        self.assertEqual(len(a),len(r));self.assertEqual(len(a),2*BUDGET)
        self.assertTrue(all(b.contains(v.cell)for v in a));self.assertTrue(all(v.cell not in occupied for v in a+r))
        self.assertEqual(len({v.cell for v in a}),len(a));self.assertTrue(set(x.cell for x in p["fit"]).isdisjoint(x.cell for x in p["validate"]))
        self.assertEqual(a,select_addresses(p,fit,cal,b,"targeted"))
        self.assertFalse(any(hasattr(v,"states")for v in a+r))

class TicketTests(unittest.TestCase):
    def fixture(self):
        w=World(277401);b,_=select_domain([s.cell for s in w.fit],[s.cell for s in w.cal])
        pool=pool_addresses(w.seed,{s.cell for s in w.fit+w.cal+w.held})
        add=(pool["fit"][0],pool["validate"][0]);rogue=pool["fit"][1]
        new=[author(w,v,b,"structured")for v in add];extra=author(w,rogue,b,"structured")
        fit=w.fit[:2];cal=w.cal[:2];o=KnowledgeBody("active-ticket-proof",[i for s in fit+cal+new+[extra]for i in s.ids],SCHEMA)
        w.install(o,fit,(0,1,2),"fit");w.install(o,cal,(0,1,2),"cal");PersistentAtlas.attach(o);g=TapeGate(o)
        data,groups=g.tape.arrays(8);fx,fy=data["fit"];cx,cy=data["validate"]
        base=oracle(w.oracle_matrices);err=np.abs(base.predict(cx)-cy)
        l=admit(g.tape,8,base,float(err.mean()),float(err.max()),len(fx),len(cx),groups,
                tuple(tuple(map(int,np.unique(fx[:,i])))for i in range(fx.shape[1])))
        return w,g,l,g.tape.roots[0],add,new,extra
    def test_exact_acquisition_old_identity_and_hidden_orphan_refusal(self):
        w,g,l,prior,add,new,extra=self.fixture();ops=acquisition(new)
        ticket=prepare(g.tape,l,prior,add,ops)
        g.transact(ops);c=certify(g.tape,l,prior,add,ticket)
        self.assertEqual(c["unchanged"],4);self.assertEqual(c["old_chain_identity"],4)
        self.assertEqual(c["added"],2);self.assertEqual(c["new_entities"],8);self.assertEqual(c["added_receipts"],12)
        # The acquired target itself remains an observed HKB fact,
        # independent of whether a reusable conditional law is admitted.
        from ..purple_hkb_deep_law_jan01.histories import request,field
        from ..hkb.joint import factual
        from ..hkb.superposition import _probe
        for sample in new:
            f=factual(g.owner,_probe(request(sample).target))
            self.assertEqual(f.evidence.status,"observed")
            self.assertEqual(len(f.evidence.pins),2)
            np.testing.assert_allclose(field(f)[8][1],sample.states[3][8],atol=1e-8)
        with self.assertRaisesRegex(ValueError,"ticket"):prepare(g.tape,l,prior,add,ops)
        with self.assertRaisesRegex(ValueError,"ticket"):certify(g.tape,l,prior,add[:-1],ticket)
        # A legitimate actual orphan changes source authority, but does
        # not create a qualified feature8 chain. Ticket must refuse it.
        oldroot=g.tape.roots[0]
        rogue=[Write(paired(extra.tag+"-event-2","rogue-"+grp,"fit",extra.ids[2],extra.target_pred,extra.ids[3],extra.states[2],extra.states[3],
                            place=("lab",extra.context,extra.time)),None)for grp in ("red","blue")]
        g.transact(rogue);self.assertIs(g.tape.roots[0],oldroot)
        with self.assertRaisesRegex(ValueError,"inventory cardinality"):certify(g.tape,l,prior,add,ticket)
    def test_missing_and_equal_value_old_pin_revision_refusal(self):
        w,g,l,prior,add,new,extra=self.fixture();ops=acquisition(new)
        with self.assertRaisesRegex(ValueError,"write plan"):prepare(g.tape,l,prior,add,ops[:-1])
        s=new[0];bad=Write(paired(s.tag+"-event-0","new-fit-author-red","validate",s.ids[0],s.before_pred,s.ids[1],
                                  s.states[0],s.states[1],place=("lab",s.context,s.time-2)),None)
        with self.assertRaisesRegex(ValueError,"write plan"):prepare(g.tape,l,prior,add,[bad]+ops[1:])
        ticket=prepare(g.tape,l,prior,add,ops)
        g.transact(ops[:-1])
        with self.assertRaisesRegex(ValueError,"inventory cardinality"):certify(g.tape,l,prior,add,ticket)
        g.transact(ops[-1:]);self.assertEqual(certify(g.tape,l,prior,add,ticket)["added"],2)
        s=w.fit[0]
        old=g.tape.roots[0].sem
        g.transact([Write(paired(s.tag+"-event-2","fit-"+grp,"fit",s.ids[2],s.target_pred,s.ids[3],
                                  s.states[2],s.states[3],place=("lab",s.context,s.time),revision=1),0)for grp in ("red","blue")])
        self.assertEqual(g.tape.roots[0].sem,old)
        with self.assertRaisesRegex(ValueError,"inventory cardinality"):certify(g.tape,l,prior,add,ticket)
if __name__=="__main__":unittest.main()
