"""FIT-group sparse selection, exact observed inputs, actual HKB packets."""
import unittest
import numpy as np
from .sparse_observed_map import fit_sparse_family,choose_sparse_control,dense_budget_control
from .benchmark_wisdm_interspace import weights,moments
from .reduced_rank_interspace import fit_family
from .observed_span import select_witness_span
from .benchmark_sparse_hkb_facets import panel

def data():
    rng=np.random.default_rng(42);g=np.repeat(np.arange(10),3)
    X=rng.normal(size=(len(g),6));Y=X[:,[2,3]]@rng.normal(size=(2,4))+rng.normal(size=(len(g),4))*.1
    return X,Y,g,((0,1),(2,3),(4,5))

class SparseMapTests(unittest.TestCase):
    def test_exact_observed_subset_and_unknown_target(self):
        X,Y,g,b=data();f=fit_sparse_family(X,Y,g,b,sizes=(1,2),ranks=(1,2))
        m=choose_sparse_control(f,1,2,method="best")
        self.assertEqual(m.selected_coordinates,(2,3))
        p=m.project_observed((2,3),X[0,[2,3]])
        self.assertEqual(p.status,"sparse_numeric_candidate_only")
        self.assertEqual(p.unknown_target_rank,2)
        self.assertFalse(hasattr(p,"approximate_full"));self.assertFalse(p.execution_permitted)
        self.assertEqual(m.project_observed((3,2),X[0,[3,2]]).status,"missing_sparse_coordinates")
        self.assertEqual(m.project_observed((2,),X[0,[2]]).status,"missing_sparse_coordinates")
        self.assertEqual(m.project_observed(tuple(range(6)),X[0]).status,"missing_sparse_coordinates")
        # Embed only for exact support audit, never use hidden source
        # values. Requested observed coordinates span every downstream
        # overlap combination; discarded input directions exactly zero.
        W=np.zeros((6,m.model.effective_rank));W[list(m.selected_coordinates)]=m.model.P/m.source_scale[:,None]
        span=select_witness_span(np.zeros((0,6)),W,tuple((i,)for i in m.selected_coordinates),budget=2)
        self.assertEqual(span.exact_rank,m.model.effective_rank)
        self.assertEqual(span.coordinate_indices,m.selected_coordinates)

    def test_group_cv_scaling_excludes_omitted_actor_exact(self):
        X,Y,g,b=data();X[g==0]+=20.;Y[g==0]-=10.
        f=fit_sparse_family(X,Y,g,b,sizes=(1,),ranks=(2,))
        score=f.scores[(1,),2];loss=[]
        for u in sorted(set(g)):
            keep=g!=u;w=weights(g[keep]);xm,xs=moments(X[keep],w);ym,ys=moments(Y[keep],w)
            x=(X[keep][:,list(score.coordinates)]-xm[list(score.coordinates)])/xs[list(score.coordinates)]
            y=(Y[keep]-ym)/ys
            m=fit_family(x,y,g[keep],ranks=(2,),fractions=(score.fraction,))[2,score.fraction]
            vx=(X[~keep][:,list(score.coordinates)]-xm[list(score.coordinates)])/xs[list(score.coordinates)]
            vy=(Y[~keep]-ym)/ys
            loss.append(float(np.mean((m.predict(vx)-vy)**2)))
        self.assertEqual(score.loss,float(np.mean(loss)))
        self.assertEqual(score.loss_se,float(np.std(loss,ddof=1)/np.sqrt(len(loss))))

    def test_equal_budget_dense_no_redundant_indices(self):
        rng=np.random.default_rng(5);g=np.repeat(np.arange(10),3)
        X=rng.normal(size=(len(g),12));Y=rng.normal(size=(len(g),12))
        blocks=tuple((i,i+1)for i in range(0,12,2))
        f=fit_sparse_family(X,Y,g,blocks,sizes=(2,),ranks=(1,2,4))
        sparse=choose_sparse_control(f,2,4,method="best")
        self.assertEqual(sparse.map_bytes,872)
        dense=choose_sparse_control(f,6,2,method="best")
        self.assertEqual(dense.map_bytes,864)
        match=dense_budget_control(f,sparse.map_bytes)
        self.assertIsNotNone(match);self.assertLessEqual(match.map_bytes,sparse.map_bytes)

    def test_repeated_group_and_invalid_inputs(self):
        X,Y,g,b=data();f=fit_sparse_family(X,Y,g,b,sizes=(1,),ranks=(2,))
        sel=g==0
        z=fit_sparse_family(np.r_[X,X[sel],X[sel]],np.r_[Y,Y[sel],Y[sel]],np.r_[g,g[sel],g[sel]],b,sizes=(1,),ranks=(2,))
        a=choose_sparse_control(f,1,2,method="best");c=choose_sparse_control(z,1,2,method="best")
        self.assertEqual(a.selected_coordinates,c.selected_coordinates);self.assertEqual(a.fit_groups,c.fit_groups)
        np.testing.assert_allclose(a.diagnostic_full(a.selected_coordinates,X[:,list(a.selected_coordinates)]),
                                   c.diagnostic_full(c.selected_coordinates,X[:,list(c.selected_coordinates)]),atol=1e-10)
        with self.assertRaises(ValueError):fit_sparse_family(X,Y,g,((0,1),(1,2)),sizes=(1,),ranks=(1,))

    def test_actual_hkb_preexisting_packet_cost_and_missing_refusal(self):
        r=panel(619);self.assertTrue(r["qualified"])
        self.assertEqual(r["selected_blocks"],r["true_blocks"])
        for h in r["held"]:
            v=h["views"]
            self.assertEqual(v["preexisting_multi_facet"]["calls"],1)
            self.assertEqual(v["full_direct"]["calls"],1)
            self.assertEqual(v["per_facet"]["calls"],2)
            self.assertLess(v["preexisting_multi_facet"]["bytes"],v["full_direct"]["bytes"])
            self.assertGreater(v["per_facet"]["bytes"],v["full_direct"]["bytes"])
            self.assertEqual(v["preexisting_multi_facet"]["groups"],v["per_facet"]["groups"])
            self.assertTrue(h["missing_refused"]);self.assertEqual(h["unknown_rank"],4)
