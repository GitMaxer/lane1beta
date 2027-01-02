"""Exact query trace reduction and HKB observed-only query source contract."""
import unittest
from dataclasses import replace
import numpy as np
from .predictive_anchor_acquisition import acquire_predictive_indices
from .anchor_acquisition import acquire_hkb,ObservedSourceQuery,acquire_indices
from .benchmark_wisdm_interspace import weights,moments
from .test_anchor_acquisition import fixture
from .test_cross_space import witness

class PredictiveAnchorTests(unittest.TestCase):
    def test_exact_greedy_direct_inverse_oracle(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(30,5));g=np.repeat(np.arange(10),3);query=rng.normal(size=(12,5))
        plan=acquire_predictive_indices(x,g,query,14)
        mu,s=moments(x,weights(g));Z=np.column_stack((np.ones(len(x)),(x-mu)/s));Q=np.column_stack((np.ones(len(query)),(query-mu)/s));C=Q.T@Q/len(Q)
        G=.1*np.eye(Z.shape[1]);selected=[];counts=np.zeros(10,int)
        for i,gain in zip(plan.selected,plan.marginal_gains,strict=True):
            candidates=[j for j in range(len(x))if j not in selected];least=min(counts[g[j]]for j in candidates);candidates=[j for j in candidates if counts[g[j]]==least]
            current=np.trace(C@np.linalg.inv(G));scores=[current-np.trace(C@np.linalg.inv(G+np.outer(Z[j],Z[j])))for j in candidates]
            self.assertEqual(i,candidates[int(np.argmax(scores))]);self.assertAlmostEqual(gain,max(scores),places=10)
            selected.append(i);counts[g[i]]+=1;G+=np.outer(Z[i],Z[i])
        self.assertAlmostEqual(plan.query_trace_after,np.trace(C@np.linalg.inv(G)),places=11)
        self.assertAlmostEqual(plan.query_trace_before-sum(plan.marginal_gains),plan.query_trace_after,places=10)
        self.assertFalse(plan.execution_permitted)

    def test_query_condition_changes_selection_and_controls_unchanged(self):
        rng=np.random.default_rng(9);x=rng.normal(size=(60,4));g=np.repeat(np.arange(10),6)
        q1=rng.normal(size=(20,4))*.01;q1[:,0]+=3;q2=q1[:,::-1].copy()
        p=acquire_predictive_indices(x,g,q1,10);q=acquire_predictive_indices(x,g,q2,10)
        self.assertNotEqual(p.selected,q.selected)
        for m in ('d_opt','farthest','prefix','random'):
            y=acquire_predictive_indices(x,g,q1,10,method=m,seed=8);z=acquire_indices(x,g,10,method=m,seed=8)
            self.assertEqual(y.selected,z.selected)
        d=acquire_predictive_indices(x,g,q1,10,method='d_opt')
        self.assertLess(p.query_trace_after,d.query_trace_after)

    def test_actual_hkb_query_source_and_no_target_reads(self):
        b,s,f,c,h,setup,x,y=fixture();query=tuple(ObservedSourceQuery(k,s[0].packets[len(f)+len(c)+i])for i,k in enumerate(h));before=b.dumps()
        p=acquire_hkb(b,*s,f,c,12,method='a_opt',predictive_queries=query,ranks=(2,),min_cal_coverage=.15)
        self.assertEqual(p.plan.query_rows,len(h));self.assertEqual(p.target_reads,12+len(c))
        self.assertFalse(set(h)&set(v.anchor for v in p.atlas.region('target').points));self.assertEqual(before,b.dumps())
        q=acquire_hkb(b,*s,f,c,12,method='a_opt',predictive_queries=(replace(query[0],source_packet=query[1].source_packet),*query[1:]),ranks=(2,))
        self.assertEqual(q.status,'query_source_not_observed');self.assertEqual(q.target_reads,0)

    def test_query_source_revocation_and_target_revision_distinct(self):
        b,s,f,c,h,setup,x,y=fixture();query=tuple(ObservedSourceQuery(k,s[0].packets[len(f)+len(c)+i])for i,k in enumerate(h))
        p=acquire_hkb(b,*s,f,c,12,method='a_opt',predictive_queries=query);i=p.plan.selected[0]
        b.write(witness('target',f'target:{i}',f'ent{i}',y[i],f'target:{i//3}:0',labels=s[1].labels,source=f'target:{i}:0',revision=1,present=False),expected_prior=0)
        q=acquire_hkb(b,*s,f,c,12,method='a_opt',predictive_queries=query)
        self.assertEqual(q.plan.selected,p.plan.selected);self.assertEqual(q.status,'target_inventory_not_observed');self.assertEqual(q.target_reads,12+len(c))
        j=len(f)+len(c);b.write(witness('source',f'source:{j}',f'ent{j}',x[j],f'source:{j}:0',labels=s[0].labels,source=f'source:{j}:0',revision=1,present=False),expected_prior=0)
        z=acquire_hkb(b,*s,f,c,12,method='a_opt',predictive_queries=query)
        self.assertEqual(z.status,'query_source_not_observed');self.assertEqual(z.target_reads,0)

    def test_selected_target_association_wrong_no_replacement(self):
        b,s,f,c,h,setup,x,y=fixture();query=tuple(ObservedSourceQuery(k,s[0].packets[len(f)+len(c)+i])for i,k in enumerate(h))
        p=acquire_hkb(b,*s,f,c,12,method='a_opt',predictive_queries=query);i,j=p.plan.selected[:2];ff=list(f)
        ff[i]=replace(f[i],target_packet=f[j].target_packet);ff[j]=replace(f[j],target_packet=f[i].target_packet)
        q=acquire_hkb(b,*s,tuple(ff),c,12,method='a_opt',predictive_queries=query)
        self.assertEqual(p.plan.selected,q.plan.selected);self.assertEqual(q.status,'target_inventory_not_observed');self.assertEqual(q.target_reads,12+len(c))
