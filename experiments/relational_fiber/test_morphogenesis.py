"""RFC14 bounded topology, causal probe and persistence regressions."""
import json
from hashlib import sha256
import unittest
import numpy as np
from semantic_atlas import AnchorStore, RoleBinding, PairSchema, _json
from morphogenesis import (Morphogenesis,Wiring,GroupBinding,pair_codes,motif_catalog,restore,
                           primitives,validate_features,design,MAX_MOTIFS,MAX_PROBE_ROWS,BLOCK)
from morphogenesis_audit import Generator,group_control


class MorphogenesisTests(unittest.TestCase):
    def setUp(self):
        self.s=PairSchema(("a","b","c","d"),.01)
        self.m=Wiring(self.s,"pin",((0,),),np.zeros(1),np.ones(1),np.zeros(1),np.ones((1,1)),.0001,.1)
        self.c=Morphogenesis(self.m)

    def world(self,name,n=4):
        store=AnchorStore(name,{"a":[1,0,0],"b":[1,1,0],"c":[0,1,0],"d":[0,0,1]})
        b=tuple(RoleBinding(f"{name}:{i}",name,self.s.roles,("a","b","c","d")) for i in range(n))
        # Future opposite of initial prediction; all experts fail.
        return store,b,{v.event:(-1.,) for v in b}

    def test_causal_probe_and_bound(self):
        s,b,y=self.world("a")
        t=self.c.issue(s,b);self.assertEqual(t.probe_cols,());self.assertEqual(t.pair_products,len(b))
        with self.assertRaises(ValueError):self.c.checkpoint()
        with self.assertRaises(ValueError):self.c.observe(t,{})
        with self.assertRaises(ValueError):self.c.issue(s,b)
        self.c.observe(t,y)
        with self.assertRaises(ValueError):self.c.observe(t,y)
        with self.assertRaises(ValueError):self.c.issue(s,b)
        s,b,y=self.world("b",MAX_PROBE_ROWS+13)
        t=self.c.issue(s,b)
        self.assertEqual(t.probe_codes.shape,(MAX_PROBE_ROWS,self.s.count))
        self.assertEqual(t.probe_codes.dtype,np.int16)
        self.assertEqual(t.pair_products,len(b)+MAX_PROBE_ROWS*(self.s.count-1))
        np.testing.assert_array_equal(t.probe_codes,np.asarray([self.s.encode(s,x) for x in b[:MAX_PROBE_ROWS]]))
        with self.assertRaises(ValueError):t.probe_codes[0,0]=0
        self.c.observe(t,y);self.assertTrue(self.c.suspended)

    def test_fixed_probe_never_scans_omitted(self):
        c=Morphogenesis(self.m,allow_growth=False)
        s,b,y=self.world("a");c.observe(c.issue(s,b),y)
        s,b,y=self.world("b");t=c.issue(s,b)
        self.assertEqual(t.probe_cols,(0,));self.assertEqual(t.pair_products,len(b))
        c.observe(t,y);self.assertEqual(len(c.buffer),1)

    def test_pending_probe_restore_and_replay(self):
        for name in ("a","b","c"):
            s,b,y=self.world(name);self.c.observe(self.c.issue(s,b),y)
        blob,digest=self.c.checkpoint();r=restore(blob,expected_digest=digest,role_snapshot="pin")
        self.assertEqual(r.checkpoint(),(blob,digest));self.assertEqual(len(r.buffer),2)
        with self.assertRaises(ValueError):restore(blob,expected_digest=digest,role_snapshot="wrong")
        with self.assertRaises(ValueError):r.issue(s,b)
        p=json.loads(blob);p["payload"]["buffer"][0]["codes"][0][0]=99999
        p["sha256"]=sha256(_json(p["payload"])).hexdigest()
        with self.assertRaises(ValueError):restore(_json(p),expected_digest=p["sha256"],role_snapshot="pin")

    def test_catalog_topology_and_budget(self):
        # Four triples, 3 wedges and 1 triangle each.
        self.assertEqual(len(motif_catalog(self.s)),16)
        self.assertEqual(sum(len(f)==3 for f in motif_catalog(self.s)),4)
        scale=PairSchema(tuple(f"r{i}" for i in range(32)),.005)
        bank=motif_catalog(scale)
        self.assertEqual(len(bank),MAX_MOTIFS);self.assertEqual(bank,motif_catalog(scale))
        self.assertEqual(len(motif_catalog(scale,0)),0)
        for f in bank:validate_features(scale,(f,))
        # Pair index 0=(0,1), 5=(2,3) are disconnected.
        with self.assertRaises(ValueError):validate_features(self.s,((0,5),))
        with self.assertRaises(ValueError):validate_features(self.s,((0,1,2),))

    def test_immutable_wiring_and_monomial_math(self):
        with self.assertRaises(ValueError):self.m.weights[0,0]=5
        q=np.array([[20,-30,40]])
        result=design(q,(0,1,3),((0,),(0,1),(0,1,3)),.01)
        np.testing.assert_allclose(result,[[.2,-.06,-.024]])

    def test_group_scope_and_parity(self):
        self.assertTrue(group_control()["cross_mean_exact"])
        s,b,_=self.world("a")
        with self.assertRaises(ValueError):GroupBinding("g","a",self.s.roles,(("a","b"),("b",),("c",),("d",)))
        group=GroupBinding("g","other",self.s.roles,(("a",),("b",),("c",),("d",)))
        with self.assertRaises(ValueError):pair_codes(self.s,s,group,self.s._all_ix)
        group=GroupBinding("g","a",self.s.roles,(("a",),("b",),("c",),("d",)))
        t=self.c.issue(s,(group,));self.assertEqual(t.pair_products,1)
        self.c.observe(t,{"g":(-1.,)})

    def test_disjoint_calibration_and_higher_order_birth(self):
        # Independent seed, hidden pure product law, no motif labels.
        g=Generator(1291);initial=g.initial();c=Morphogenesis(Wiring.from_atlas(initial))
        old=c.models[0].digest;proposal=None
        for _ in range(BLOCK+2):
            s,b,y=g.world("C")
            r=c.observe(c.issue(s,b),y)
            if r["proposal"]:proposal=r["proposal"]
        self.assertTrue(proposal["accepted"]);self.assertTrue(proposal["structural"])
        self.assertEqual(c.models[0].digest,old);self.assertEqual(len(c.models),2)
        self.assertEqual(set(c.models[1].features),set(g.laws["C"]))
        groups=[set(proposal[k]) for k in ("fit_worlds","select_worlds","cal_worlds")]
        self.assertEqual(len(set.union(*groups)),BLOCK)
        self.assertTrue(all(not a&b for i,a in enumerate(groups) for b in groups[i+1:]))
        self.assertLess(proposal["calibration_loss"],proposal["fixed_calibration_loss"]*.1)
        self.assertEqual(len(c.birth_receipts),1)
        self.assertEqual(len(json.loads(c.birth_receipts[0])["evidence_sha256"]),BLOCK)
        blob,digest=c.checkpoint();self.assertEqual(restore(blob,expected_digest=digest,role_snapshot=g.pin).checkpoint(),(blob,digest))
        corrupted=json.loads(blob);r=corrupted["payload"]["birth_receipts"][0]
        r["cal_worlds"][0]=r["fit_worlds"][0]
        corrupted["sha256"]=sha256(_json(corrupted["payload"])).hexdigest()
        with self.assertRaises(ValueError):restore(_json(corrupted),expected_digest=corrupted["sha256"],role_snapshot=g.pin)

    def test_constant_outcomes_are_not_accepted_as_topology(self):
        proposal=None
        for i in range(BLOCK+1):
            s,b,y=self.world(f"f{i}")
            r=self.c.observe(self.c.issue(s,b),y)
            if r["proposal"]:proposal=r["proposal"]
        self.assertIsNotNone(proposal);self.assertFalse(proposal["accepted"])
        self.assertEqual(len(self.c.models),1);self.assertFalse(self.c.buffer)


if __name__=="__main__":unittest.main()
