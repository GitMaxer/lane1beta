import copy
import unittest
from dataclasses import replace
import numpy as np
from position_operators import HopBatch, PositionBank, OrthoMap, digest
from position_audit import structured, make_splits

class PositionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(625)
        cls.x=rng.normal(size=(1024,24))
        cls.x/=np.linalg.norm(cls.x,axis=1,keepdims=True)
        cls.law=structured(632)
        cls.splits=make_splits(cls.x,cls.law,633,"structured")
        cls.bank=PositionBank(*cls.splits)

    def test_power_unseen_positions_repeated_order(self):
        b=self.bank
        self.assertTrue(b.accepted)
        self.assertEqual((b.kind,b.fit_max,b.cal_max,b.max_position),("power",2,4,5))
        x=self.x[800:808]
        aa=("1","0","1","3","2","0"); y=x
        for p,a in enumerate(aa): y=y@self.law[int(a),p]
        out,r=b.predict(x,aa)
        self.assertTrue(r["accepted"])
        np.testing.assert_allclose(out,y,atol=1e-10)
        np.testing.assert_allclose(out@out.T,x@x.T,atol=1e-10)
        old,_=b.predict(x,aa[:-1]); np.testing.assert_array_equal(old,r["trace"][-2])
        rev,_=b.predict(x,aa[::-1]); self.assertGreater(np.linalg.norm(rev-out),.1)

    def test_unknown_full_abstention(self):
        for aa in [("0","unknown"),("0",)*7,()]:
            y,r=self.bank.predict(self.x[:2],aa)
            self.assertFalse(r["accepted"]); np.testing.assert_array_equal(y,self.x[:2])

    def test_calibration_rejects_nonorthogonal_and_static(self):
        for kind,law in [("expansion",self.law),("structured",{(a,p):self.law[a,0] for a in range(4) for p in range(6)})]:
            bank=PositionBank(*make_splits(self.x,law,960,kind))
            self.assertFalse(bank.accepted)

    def test_cross_split_leakage_and_event_replay(self):
        f,s,c=self.splits; b=s[0]
        for field in ("sources","group","world","events"):
            bad=replace(b,**{field:getattr(f[0],field)})
            with self.assertRaises(ValueError): PositionBank(f,[bad,*s[1:]],c)
        with self.assertRaises(ValueError): PositionBank([*f,f[0]],s,c)

    def test_checkpoint_exact_and_external_pin(self):
        cp=self.bank.checkpoint(); pin=cp["sha256"]
        self.assertEqual(self.bank.receipt(),PositionBank.replay(cp,pin).receipt())
        cp["payload"]["splits"][0][0]["x"][0][0]+=.01
        cp["sha256"]=digest(cp["payload"])
        with self.assertRaises(ValueError): PositionBank.replay(cp,pin)

    def test_readonly_and_invalid_matrix(self):
        b=self.splits[0][0]
        with self.assertRaises(ValueError): b.x.flags.writeable=True
        with self.assertRaises(ValueError): replace(b,x=b.x*np.nan)
        with self.assertRaises(ValueError): replace(b,position=True)
        with self.assertRaises(ValueError): OrthoMap.encode(np.eye(24)*2)

    def test_compact_powers_actual_count(self):
        m=self.bank.models["power"]
        self.assertEqual(m.positions[1].kind,"compact")
        self.assertEqual(len(m.local_powers),4)
        self.assertEqual(m.coefficients,276)
        _,w=m.hop(self.x[:2],"0",5)
        self.assertEqual(w,200)
        # One cached local power must equal five generator applications.
        z=m.actions["0"].apply(self.x[:2])
        for _ in range(5): z=m.positions[1].apply(z)
        y,_=m.hop(self.x[:2],"0",5)
        np.testing.assert_allclose(y,z,atol=1e-12)

    def test_no_rank_no_promotion(self):
        f,s,c=self.splits
        with self.assertRaises(ValueError):
            PositionBank([replace(b,x=np.ones_like(b.x)*.1) for b in f],s,c)

if __name__=="__main__": unittest.main()
