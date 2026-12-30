"""R16b companion tests; original donor frozen and unchanged."""
import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
from precomputed_sparse_guard_strict import StrictPrecompiledBank
from precomputed_sparse_guard import PrecompiledBank
from compile_frozen_monomials import decision
from adaptive_family_geometry import lib

HERE=Path(__file__).resolve().parent

class StrictTests(unittest.TestCase):
    def setUp(self):
        self.M=np.zeros((8,193),dtype=np.float64)
        self.M[:,0]=1.
        self.x=np.zeros(193,dtype=np.float64)
        self.x[0]=1.

    def test_exact_donor_pin(self):
        self.assertEqual(hashlib.sha256((HERE/"precomputed_sparse_guard.py").read_bytes()).hexdigest(),
          "afe69be4fc41654082a8bfb92e15bd2887ad2e22d0ce7813f99ae7aaea82603e")

    def test_immutable_owned(self):
        b=StrictPrecompiledBank(self.M)
        self.M[0,0]=-1.
        self.assertEqual(b.evaluate(self.x,None)[0][0],1.)
        with self.assertRaises(ValueError):
            b.matrix.setflags(write=True)
        with self.assertRaises(ValueError):
            b.bound.setflags(write=True)
        with self.assertRaises((AttributeError,TypeError)):
            b._rows=()
        self.assertIsInstance(b._rows,tuple)
        self.assertTrue(all(isinstance(x,bytes) for row in b._rows for x in row))
        donor=PrecompiledBank(self.M)
        donor.weights[0][0]=42.
        self.assertEqual(donor.evaluate(self.x,None)[0][0],42.)
        self.assertEqual(donor.matrix[0,0],-1.)

    def test_full_source_validation_even_inactive(self):
        b=StrictPrecompiledBank(self.M)
        for i in (0,1,192):
            for bad in (np.nan,np.inf,-np.inf,1.01,-1.01):
                x=self.x.copy()
                x[i]=bad
                self.assertIsNone(b.evaluate(x,None)[0])
        x=np.zeros(193);x[1]=np.nan
        donor=PrecompiledBank(self.M)
        self.assertFalse(np.isfinite(donor.evaluate(x,None)[0]).all())
        self.assertIsNone(b.evaluate(x,None)[0])
        for bad in (self.x.astype(np.float32),self.x.reshape(1,-1),self.x.tolist(),np.zeros(194)):
            self.assertIsNone(b.evaluate(bad,None)[0])

    def test_matrix_threshold_validation(self):
        b=StrictPrecompiledBank(self.M)
        for bad in (True,np.nan,np.inf,-1.,-np.inf,"0.1",[],10**1000):
            self.assertIsNone(b.evaluate(self.x,bad)[0])
        for bad in (np.zeros((1,193)),self.M.astype(np.float32),self.M.tolist(),
                    np.full((8,193),np.nan),np.full((8,193),1.e308)):
            with self.assertRaises(ValueError):
                StrictPrecompiledBank(bad)
        self.assertIsNotNone(b.evaluate(self.x,0.)[0])

    def test_dense_fallback_exact(self):
        for coefficient,threshold in ((0.,None),(1e-8,None),(1.,1.),(-1.,1.)):
            m=self.M*coefficient
            b=StrictPrecompiledBank(m)
            y,f,reason=b.evaluate(self.x,threshold)
            self.assertTrue(f)
            self.assertEqual(reason,"dense_numeric_guard")
            self.assertEqual(y.tobytes(),(m@self.x).tobytes())

    def test_seeded_finite_decision_equivalence(self):
        for seed in (7013,7019,7027):
            rng=np.random.default_rng(seed)
            m=rng.normal(size=(8,193))
            m[np.abs(m)<1.5]=0.
            b=StrictPrecompiledBank(m)
            d=PrecompiledBank(m)
            for x in rng.uniform(-1,1,size=(90,193)):
                dense=m@x
                for threshold in (None,float(np.min(np.abs(dense))),1.):
                    y,f,_=b.evaluate(x,threshold)
                    old,_,_=d.evaluate(x,threshold)
                    self.assertEqual(decision(y,threshold),decision(dense,threshold))
                    self.assertEqual(decision(y,threshold),decision(old,threshold))
                    self.assertTrue(np.all(np.abs(y-dense)<=b.bound))
                    if f:
                        self.assertEqual(y.tobytes(),dense.tobytes())

    def test_actual_frozen_source_features_fixed_synthetic_matrix(self):
        # Actual exact R15 source inventories and actual library primitives,
        # not trained R15 matrices/decisions (full raw archives external).
        rng=np.random.default_rng(7051)
        m=rng.normal(size=(8,193))
        m[np.abs(m)<1.5]=0.
        b=StrictPrecompiledBank(m)
        d=PrecompiledBank(m)
        n=0
        files=sorted(list((HERE/"r15_primary").glob("*_sources.json"))+list((HERE/"r15_reserve").glob("*_sources.json")))
        self.assertEqual(len(files),24)
        for f in files:
            rows=json.loads(f.read_text())
            held=[r for r in rows if r.get("split","").lower()=="held"]
            # Exact published inventory rows, evenly sample fixed 16 per file,
            # independent of predictions. Report source fixture, not trial.
            chosen=(held or rows)[:16]
            self.assertEqual(len(chosen),16)
            for r in chosen:
                x,_=lib(r["first"])
                dense=m@x
                threshold=float(np.min(np.abs(dense)))
                old,_,_=d.evaluate(x,threshold)
                y,fb,_=b.evaluate(x,threshold)
                self.assertEqual(decision(y,threshold),decision(old,threshold))
                self.assertEqual(y.tobytes(),dense.tobytes())
                self.assertTrue(fb)
                n+=1
        self.assertEqual(n,384)

if __name__=="__main__":
    unittest.main()
