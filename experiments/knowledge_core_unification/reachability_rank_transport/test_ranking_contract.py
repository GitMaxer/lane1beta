"""Detached exact donor parity plus strict malformed admission controls."""
import unittest,copy
import numpy as np
import ranking as r
from ranking_contract import StrictRankShell,exact_indices,strict_scores,strict_choose

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X,cls.A,cls.V,cls.Q=r.shell()
        cls.Y=np.column_stack([cls.X,cls.X[:,0]*cls.X[:,1]*3])
        cls.F={"bilinear":cls.Y.copy(),"transport":cls.Y*.3,"event_transport":-cls.Y}
    def models(self):
        return r.RankShell(self.X,self.A,self.Y[self.A],self.F),StrictRankShell(self.X,self.A,self.Y[self.A],self.F)
    def test_exact_valid_query_and_receipt(self):
        a,b=self.models();self.assertEqual(a.record(),b.record())
        for q in (self.V,self.Q,self.Q[:1],self.Q[[0,3,7]],np.array([self.Q[0],self.Q[0]])):
            x,y=a.query(q),b.query(q)
            for k in ("risk","nearest","trusted","indices"):np.testing.assert_array_equal(x[k],y[k])
            for k in r.MODES:np.testing.assert_array_equal(x["pred"][k],y["pred"][k])
    def test_exact_scores_and_choice(self):
        a,b=self.models();x,y=a.query(self.Q),b.query(self.Q);g=self.Y[self.Q[0]]
        v=[{"qualified":True,"u":self.X[i].tolist()}for i in self.V]
        for mode in r.MODES:
            np.testing.assert_array_equal(r.scores(x,g,mode),strict_scores(y,g,mode))
            self.assertEqual(r.choose(x,self.X,g,mode,v),strict_choose(y,self.X,g,mode,v))
    def test_fractional_anchor_and_query_rejected(self):
        # Actual frozen donor silently truncates these accepted coordinates.
        a=r.RankShell(self.X,self.A.astype(float)+.25,self.Y[self.A],self.F)
        np.testing.assert_array_equal(a.A,self.A)
        with self.assertRaises((ValueError,RuntimeError)):StrictRankShell(self.X,self.A.astype(float)+.25,self.Y[self.A],self.F)
        _,b=self.models();before=b.record()
        i=int(self.Q[0]);self.assertEqual(a.query([i+.75])["indices"].tolist(),[i])
        for bad in ([i+.75],[True],[i,False],np.array([i],dtype=float),np.array([i],dtype=object),[-1],[2**80],np.array([2**64-1],dtype=np.uint64),[],[[i]]):
            with self.assertRaises((ValueError,RuntimeError)):b.query(bad)
            self.assertEqual(before,b.record())
    def test_exact_integer_domain_and_train(self):
        for val in ([1,2],(np.int32(1),np.uint8(2)),np.array([1,2],dtype=np.uint64),range(1,3)):
            np.testing.assert_array_equal(exact_indices(val,10,unique=True),[1,2])
        for val in ([1,1],[1,True],[1.,2.],np.array([True]),np.array([1,2],dtype=object)):
            with self.assertRaises((ValueError,RuntimeError)):exact_indices(val,10,unique=True)
        _,b=self.models()
        with self.assertRaises((ValueError,RuntimeError)):b.neighbors([int(self.Q[0])],[0.2,1.2,2.2,3.2])
    def test_returned_receipt_is_independent(self):
        a,b=self.models();original=b.record()
        c=a.record();c["calibration"]["bilinear"]["forward_rms"]=123.;c["folds"][0]["train"][0]=-99
        self.assertEqual(a.record()["calibration"]["bilinear"]["forward_rms"],123.)
        z=b.record();z["calibration"]["bilinear"]["forward_rms"]=123.;z["folds"][0]["train"][0]=-99
        self.assertEqual(b.record(),original)
    def test_strict_query_trust_and_validator_inputs(self):
        _,b=self.models();q=b.query(self.Q);g=self.Y[self.Q[0]]
        # Actual frozen scores interprets integer ~trust as negative penalty;
        # new public boundary refuses instead of casting.
        wrong=copy.deepcopy(q);wrong["trusted"]=q["trusted"].astype(np.int64)
        with self.assertRaises((ValueError,RuntimeError)):strict_scores(wrong,g,"rank_trust")
        for key,val in (("risk",np.full(len(self.Q),np.nan)),("risk",np.full(len(self.Q),-1.)),("nearest",np.zeros(1)),("indices",self.Q.astype(float)+.1),("indices",np.repeat(self.Q[0],len(self.Q)))):
            z=copy.deepcopy(q);z[key]=val
            with self.assertRaises((ValueError,RuntimeError)):strict_choose(z,self.X,g,"rank_trust",[])
        u=self.X[self.V[0]].tolist()
        for v in ([{"qualified":"false","u":u}],[{"qualified":True,"u":[0.]*r.D}],[{"qualified":True,"u":[float("nan")]*r.D}]):
            with self.assertRaises((ValueError,RuntimeError)):strict_choose(q,self.X,g,"rank_trust",v)
        self.assertEqual(strict_choose(q,self.X,g,"rank_trust",[{"qualified":False,"u":u}]),r.choose(q,self.X,g,"rank_trust",[{"qualified":False,"u":u}]))
if __name__=="__main__":unittest.main()
