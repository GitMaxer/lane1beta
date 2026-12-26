"""Independent frozen-feature full-vocabulary and frontier tests."""
import unittest
import numpy as np
from tools.probes.sll_active_vocabulary import (active_vocab_intervention as solve,
    verify_full_vocabulary as verify, ColumnSource, _scan, _frontier_scores)


class ActiveVocabularyTests(unittest.TestCase):
    def test_hidden_competitor_added_and_final_full_scan(self):
        x=np.array([[1.,0.]])
        w=np.array([[.6,.7,.65,-1.],[.8,np.sqrt(.51),np.sqrt(1-.65**2),0.]],dtype=np.float32)
        kw=dict(radius=.5,mutable_columns=[False,True,True,False],chunk=2,max_constraints=4)
        before=w.copy();r=solve(x,w,[0],.05,**kw)
        self.assertEqual(r['status'],'VERIFIED_FULL_REGISTERED_VOCAB_CANDIDATE')
        self.assertEqual(r['active_pairs'],[[0,1],[0,2]])
        self.assertGreaterEqual(len(r['rounds']),2)
        self.assertEqual(r['full_vocabulary_scans'],2)
        self.assertTrue(r['final_audit']['verified'])
        v=verify(x,w,[0],.05,radius=.5,mutable_columns=kw['mutable_columns'],patch=r['candidate'],chunk=1)
        self.assertTrue(v['verified']);np.testing.assert_array_equal(w,before)

    def test_frontier_exact_against_independent_scan_with_ties(self):
        rng=np.random.default_rng(42);d,v,m=7,37,8
        w=rng.normal(size=(d,v));w/=np.linalg.norm(w,axis=0);w[:,8]=w[:,7]
        x=rng.normal(size=(m,d));y=rng.integers(v,size=m)
        src=ColumnSource(w);empty=np.array([],dtype=int);values=np.empty((d,0))
        frontier=_scan(src,x,y,5,empty,values,10)
        for cols in (np.array([],dtype=int),np.array([2,7,8,11,30]),np.arange(9)):
            vals=w[:,cols].copy()
            if len(cols):
                vals+=.1*rng.normal(size=vals.shape);vals/=np.linalg.norm(vals,axis=0)
            b,i=_frontier_scores(src,x,y,frontier,cols,vals)
            b2,i2=_scan(src,x,y,3,cols,vals,1)
            np.testing.assert_allclose(b,b2[:,0],rtol=0,atol=2e-15)
            np.testing.assert_array_equal(i,i2[:,0])
        with self.assertRaises(ValueError):_frontier_scores(src,x,y,frontier,np.arange(10),w[:,:10])
        # Equal strongest rivals use the earlier registered column, across chunks.
        w=np.array([[1.,.8,.8],[0.,.6,.6]])
        r=verify(np.array([[1.,0.]]),w,[0],.1,radius=0.,chunk=1)
        self.assertEqual(r['strongest_foil_columns'],[1])

    def test_full_frontier_when_all_columns_touched(self):
        w=np.eye(3);x=np.eye(3);y=np.arange(3);src=ColumnSource(w)
        cols=np.arange(3);vals=np.roll(w,1,axis=1);empty=np.array([],dtype=int)
        f=_scan(src,x,y,2,empty,np.empty((3,0)),2)
        b,i=_frontier_scores(src,x,y,f,cols,vals)
        s,j=_scan(src,x,y,1,cols,vals,1)
        np.testing.assert_array_equal(b,s[:,0]);np.testing.assert_array_equal(i,j[:,0])

    def test_zero_and_protected_columns_and_invalid_patch(self):
        w=np.array([[1.,0.,0.],[0.,1.,0.]],dtype=np.float32);x=np.array([[1.,0.]])
        with self.assertRaises(ValueError):verify(x,w,[0],.1,radius=2.,patch={'column_indices':[2],'values':np.array([[1.],[0.]],dtype=np.float32)})
        with self.assertRaises(ValueError):verify(x,w,[0],.1,radius=2.,mutable_columns=[True,False,True],patch={'column_indices':[1],'values':np.array([[1.],[0.]],dtype=np.float32)})
        with self.assertRaises(ValueError):verify(x,w,[0],.1,radius=2.,protected_basis=np.array([[1.],[0.]]),protected_radius=0.,patch={'column_indices':[1],'values':np.array([[1.],[0.]],dtype=np.float32)})
        w[0,2]=np.nan
        with self.assertRaises(ValueError):verify(x,w,[0],.1,radius=0.)

    def test_original_infeasibility_and_buffer_not_a_certificate(self):
        w=np.eye(2);x=np.array([[1.,0.]])
        r=solve(x,w,[0],1.1,radius=0.,chunk=1)
        self.assertEqual(r['status'],'NUMERICAL_FULL_VOCAB_INFEASIBILITY_WITNESS')
        self.assertTrue(r['rounds'][0]['used_original_fallback'])
        # Original exact margin is satisfied, but conservative numerical guard
        # does not certify it. Buffered infeasibility must not be propagated.
        r=solve(x,w,[0],1.,radius=0.,chunk=1)
        self.assertEqual(r['status'],'INCONCLUSIVE');self.assertIsNone(r['candidate'])

    def test_budget_exhaustion_does_not_return_partial_patch(self):
        w=np.array([[.6,.7,.65],[.8,np.sqrt(.51),np.sqrt(1-.65**2)]])
        r=solve(np.array([[1.,0.]]),w,[0],.05,radius=.5,mutable_columns=[False,True,True],max_rounds=1)
        self.assertEqual(r['status'],'INCONCLUSIVE');self.assertIsNone(r['candidate'])
        self.assertEqual(r['stop_reason'],'round_budget')
        self.assertEqual(r['full_vocabulary_scans'],1)

    def test_known_feasible_full_vocab_no_false_witness(self):
        rng=np.random.default_rng(42)
        verified=0
        for _ in range(20):
            d,v,m=7,12,5
            w=rng.normal(size=(d,v));w/=np.linalg.norm(w,axis=0)
            final=w+.05*rng.normal(size=w.shape);final/=np.linalg.norm(final,axis=0)
            x=rng.normal(size=(m,d));scores=x@final
            order=np.argsort(scores,axis=1);y=order[:,-1];other=order[:,-2]
            margin=.99*(scores[np.arange(m),y]-scores[np.arange(m),other])
            rho=float(np.linalg.norm(final-w))+1e-8
            r=solve(x,w,y,margin,radius=rho,max_rounds=4,max_constraints=24,sweeps=32)
            self.assertNotEqual(r['status'],'NUMERICAL_FULL_VOCAB_INFEASIBILITY_WITNESS')
            if r['candidate'] is not None:
                self.assertTrue(verify(x,w,y,margin,radius=rho,patch=r['candidate'])['verified'])
                verified+=1
            elif r['status']=='ALREADY_SATISFIED':
                verified+=1
        self.assertGreaterEqual(verified,10)

    def test_fully_satisfied_baseline(self):
        w=np.eye(3);r=solve(w,w,[0,1,2],.1,radius=0.)
        self.assertEqual(r['status'],'ALREADY_SATISFIED')
        self.assertTrue(r['full_registered_vocabulary_verified']);self.assertEqual(r['full_vocabulary_scans'],1)


    def test_cancellation_does_not_certify_identical_columns(self):
        x=np.array([[-8530439275735801.,8793979748628286.,-2.3043446547888125e17]])
        column=np.array([.3743294627595972,-.9259898808264151,-.04919546642926429])
        w=np.stack([column,column],axis=1)
        for chunk in (1,2):
            v=verify(x,w,[0],.1,radius=0.,chunk=chunk)
            self.assertFalse(v['verified'])
            self.assertGreater(v['roundoff_guard'][0],0.)
            r=solve(x,w,[0],.1,radius=0.,chunk=chunk)
            self.assertNotEqual(r['status'],'ALREADY_SATISFIED')
            self.assertIsNone(r['candidate'])

if __name__=='__main__':unittest.main()
