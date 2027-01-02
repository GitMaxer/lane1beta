"""Both-axis holdout, loss accounting and unchanged candidate budget."""
import unittest
import numpy as np
from .blocked_sparse_cv import make_blocked_folds,fit_blocked_sparse_family
from .sparse_observed_map import fit_sparse_family,choose_sparse_control
from .benchmark_wisdm_interspace import weights,moments
from .reduced_rank_interspace import fit_family


def data():
    rng=np.random.default_rng(42)
    g=np.repeat(np.arange(10),4);a=np.tile(np.arange(4),10).astype(str)
    y=np.eye(4)[a.astype(int)]
    X=np.column_stack((y+rng.normal(0,.15,y.shape),y))
    return X,y,g,a,((0,1,2,3),(4,5,6,7))

class BlockedCVTests(unittest.TestCase):
    def test_exact_both_axis_holdout_missing_row(self):
        _,_,g,a,_=data();g,a=g[1:],a[1:]
        folds=make_blocked_folds(g,a,seed=5);seen=[]
        self.assertEqual(len(folds),15)
        for f in folds:
            ti,vi=list(f.train_indices),list(f.validation_indices)
            self.assertFalse(set(g[ti])&set(g[vi]));self.assertFalse(set(a[ti])&set(a[vi]))
            self.assertEqual(ti,list(np.flatnonzero(~np.isin(g,f.held_actors)&~np.isin(a,f.held_activities))))
            self.assertEqual(vi,list(np.flatnonzero(np.isin(g,f.held_actors)&np.isin(a,f.held_activities))))
            seen.extend(vi);self.assertFalse(f.execution_permitted)
        self.assertEqual(sorted(seen),list(range(len(g))))
        self.assertEqual(folds,make_blocked_folds(g,a,seed=5))

    def test_candidate_budget_and_fold_loss(self):
        X,Y,g,a,b=data();old=fit_sparse_family(X,Y,g,b,sizes=(1,),ranks=(2,))
        z=fit_blocked_sparse_family(X,Y,g,a,b,sizes=(1,),ranks=(2,),seed=5)
        self.assertEqual(set(old.scores),set(z.family.scores));self.assertEqual(z.evaluated_rows,len(g))
        self.assertEqual(z.min_training_groups,8);self.assertFalse(z.execution_permitted)
        # Compute a selected candidate with the public exact fit and only training-fold scaling.
        score=z.family.scores[(0,),2];sums=np.zeros(10);counts=np.bincount(g)
        for f in z.folds:
            ti,vi=list(f.train_indices),list(f.validation_indices);w=weights(g[ti])
            xm,xs=moments(X[ti],w);ym,ys=moments(Y[ti],w)
            x=(X[ti]-xm)/xs;y=(Y[ti]-ym)/ys
            vx=(X[vi]-xm)/xs;vy=(Y[vi]-ym)/ys
            m=fit_family(x[:,:4],y,g[ti],ranks=(2,),fractions=(score.fraction,))[2,score.fraction]
            np.add.at(sums,g[vi],np.mean((m.predict(vx[:,:4])-vy)**2,axis=1))
        np.testing.assert_allclose(sums/counts,score.group_losses,atol=1e-12,rtol=0)
        self.assertEqual(choose_sparse_control(old,1,2,method='best').map_bytes,
                         choose_sparse_control(z.family,1,2,method='best').map_bytes)

    def test_refuse_lower_independent_rank_capacity(self):
        X,Y,g,a,b=data()
        with self.assertRaisesRegex(ValueError,'independent rank capacity'):
            fit_blocked_sparse_family(X,Y,g,a,b,sizes=(1,),ranks=(4,),actor_folds=2)

    def test_controlled_context_lookup_vs_invariant_signal(self):
        rng=np.random.default_rng(42);g=np.repeat(np.arange(10),4);a=np.tile(np.arange(4),10).astype(str)
        y=np.array([-2.,1.,-1.,2.])[a.astype(int),None]
        x=np.hstack((y+rng.normal(0,.15,y.shape),rng.normal(size=(len(g),3)),np.eye(4)[a.astype(int)]))
        b=((0,1,2,3),(4,5,6,7));o=fit_sparse_family(x,y,g,b,sizes=(1,),ranks=(1,))
        n=fit_blocked_sparse_family(x,y,g,a,b,sizes=(1,),ranks=(1,),seed=5).family
        self.assertEqual(choose_sparse_control(o,1,1,method='best').selected_blocks,(1,))
        self.assertEqual(choose_sparse_control(n,1,1,method='best').selected_blocks,(0,))
