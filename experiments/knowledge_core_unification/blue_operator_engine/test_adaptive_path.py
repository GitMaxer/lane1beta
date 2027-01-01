"""Path discovery contracts, delayed budget and cache parity."""
import unittest
import numpy as np
from experiments.knowledge_core_unification.blue_operator_engine.adaptive_path import (
    PathPolicy,ScalarFeedback,Chemistry,PathExecutor)
from experiments.knowledge_core_unification.blue_operator_engine.latent_chart import LatentChart
from experiments.knowledge_core_unification.blue_operator_engine.local_unitary import LocalUnitary,givens


class TestAdaptivePath(unittest.TestCase):
    def setUp(self):
        self.names=("A","B","C","D")
        self.ctx=(0,1,1);self.high=Chemistry(1.,.02)
    def test_only_admit_after_delayed_feedback(self):
        p=PathPolicy(self.names,seed=1)
        self.assertEqual(len(p.paths),4)
        t=p.choose(self.ctx,self.high,5)
        self.assertEqual(len(p.paths),4)
        self.assertEqual(len(t.path),1)
        p.observe(ScalarFeedback(t.id,0.))
        self.assertEqual(len(p.paths),6)
        self.assertTrue(all(a["ticket"]==t.id for a in p.admissions))
        with self.assertRaises(ValueError):p.observe(ScalarFeedback(t.id,1.))
        with self.assertRaises(ValueError):p.observe(ScalarFeedback(999,1.))
    def test_terminal_only_no_fabricated_prefixes(self):
        p=PathPolicy(self.names,strategy="flat",seed=2)
        t=p.force_observation_ticket(self.ctx,self.high,("A","B"),5)
        with self.assertRaises(ValueError):p.observe(ScalarFeedback(t.id,0.,(1.,)))
        p.observe(ScalarFeedback(t.id,0.))
        self.assertEqual(p.prefix.records,0)
        self.assertEqual(p.metrics()["feedback_scalars"],1)
    def test_intermediate_observed_and_budget_charged(self):
        p=PathPolicy(self.names,mode="intermediate",strategy="flat",seed=2)
        t=p.force_observation_ticket(self.ctx,self.high,("A","B","C"),3)
        p.observe(ScalarFeedback(t.id,1.,(1.,0.)))
        self.assertEqual(p.feedback_count,3)
        self.assertEqual(p.intermediate_count,2)
        self.assertEqual(p.prefix.exact[(self.ctx,3,("A",))],[1,1.])
        self.assertEqual(p.prefix.exact[(self.ctx,3,("A","B"))],[1,0.])
        t2=p.choose(self.ctx,self.high,1)
        self.assertEqual(t2.feedback_units,1)
        self.assertEqual(len(t2.path),1)
    def test_chemistry_depth_cap(self):
        p=PathPolicy(self.names,strategy="flat")
        self.assertEqual(len(p.paths),84)
        low=Chemistry(.3,.2)
        for _ in range(8):
            t=p.choose(self.ctx,low,8);self.assertEqual(len(t.path),1)
            p.observe(ScalarFeedback(t.id,0.))
        with self.assertRaises(ValueError):Chemistry(float("nan"),0)
        with self.assertRaises(ValueError):p.choose(self.ctx,self.high,0)
    def test_no_hidden_state_update_in_greedy(self):
        p=PathPolicy(self.names)
        t=p.choose(self.ctx,self.high,4);p.observe(ScalarFeedback(t.id,1.))
        before=p.metrics().copy()
        p.select_greedy((1,1,0),self.high)
        self.assertEqual(before,p.metrics())
    def test_sham_context_only(self):
        p=PathPolicy(self.names,strategy="flat",sham=True)
        t=p.force_observation_ticket(self.ctx,self.high,("A","B"),3)
        p.observe(ScalarFeedback(t.id,1.))
        self.assertEqual(p.feedback_count,1)
        self.assertNotIn((self.ctx,3,("A","B")),p.terminal.exact)
        self.assertIn(((1,1,1),3,("A","B")),p.terminal.exact)
    def test_conditional_edge_observations_only(self):
        p=PathPolicy(self.names,mode="intermediate",strategy="flat",factor_model=True)
        t=p.force_observation_ticket(self.ctx,self.high,("A","B","C"),3)
        p.observe(ScalarFeedback(t.id,0.,(0.,1.)))
        self.assertEqual(p.edges.observations,1) # no edge2/3 when first prefix fails
        t=p.force_observation_ticket(self.ctx,self.high,("A","B","C"),3)
        p.observe(ScalarFeedback(t.id,1.,(1.,1.)))
        self.assertEqual(p.edges.observations,4)
        self.assertEqual(p.lengths.observations,1)
        q=PathPolicy(self.names,strategy="flat",factor_model=True)
        t=q.force_observation_ticket(self.ctx,self.high,("A","B"),3)
        q.observe(ScalarFeedback(t.id,1.))
        self.assertEqual(q.edges.observations,0) # terminal-only compound is no edge oracle

    def test_program_template_not_edge_credit(self):
        p=PathPolicy(self.names,strategy="flat",program_model=True)
        a=p.force_observation_ticket(self.ctx,self.high,("A","B"),3)
        p.observe(ScalarFeedback(a.id,0.));self.assertEqual(p.programs.observations,0)
        b=p.force_observation_ticket(self.ctx,self.high,("A","B"),3)
        p.observe(ScalarFeedback(b.id,1.));self.assertEqual(p.programs.observations,2)
        self.assertEqual(p.edges.observations,0)

    def test_retention_license_revoked_by_failure(self):
        p=PathPolicy(self.names,strategy="flat",factor_model=True,retention_guard=True)
        for reward in (1.,1.):
            a=p.force_observation_ticket(self.ctx,self.high,("A","B"),3)
            p.observe(ScalarFeedback(a.id,reward))
        self.assertEqual(p._verified_program(self.ctx,3,sorted(p.paths)),("A","B"))
        a=p.force_observation_ticket(self.ctx,self.high,("A","B"),3)
        p.observe(ScalarFeedback(a.id,0.))
        self.assertIsNone(p._verified_program(self.ctx,3,sorted(p.paths)))

    def test_executor_lru_parity(self):
        n=8;groups=tuple((i,i+1)for i in range(0,n,2))
        a=LocalUnitary(groups,tuple(givens(.5+i/20,.3+i)for i in range(4)))
        b=LocalUnitary(groups,tuple(givens(.2+i/20,.7+i)for i in range(4)))
        chart=LatentChart(np.eye(n,dtype=complex),("A","B"),(a,b))
        x=np.random.default_rng(42).normal(size=n)+1j*np.random.default_rng(43).normal(size=n)
        e=PathExecutor(chart,cache_limit=1)
        for p in (("A","B"),("A","B"),("B","A")):
            np.testing.assert_allclose(e.run(x,p),chart.apply_path(x,p),atol=1e-14)
        self.assertEqual((e.hit,e.miss,e.evicted),(1,2,1))
        self.assertEqual(e.operations,2*chart.fused_products(("A","B"))+2*n*n+2*n)

if __name__=="__main__":unittest.main()
