import unittest
from dataclasses import replace
import numpy as np
from ..hkb.body import KnowledgeBody,_receipt
from .sequential_chart import fit_sequential
from .ood_sequential import fit_support,calibrate_support,choose_support,METHODS
from .ood_sequential_hkb import acquire_ood,serve_ood_current
from .sequential_chart_hkb import serve_sequential_current
from .test_cross_space import witness
from .test_multichart_acquisition import fixture

class OODTests(unittest.TestCase):
    def test_exact_crossed_fit_support_and_ood_refusal(self):
        rng=np.random.default_rng(42);g=np.repeat(np.arange(5),12);region=np.tile(np.repeat(np.arange(3),4),5);A=rng.normal(size=(60,4));B=rng.normal(size=(60,4));Y=A+B
        base=fit_sequential(A,B,Y,g);s=fit_support(A,B,Y,g,region);self.assertEqual(s.shift_rows,len(A))
        q=np.full((2,4),100.);score,ok=s.evaluate(base,q,'nearest_gain');self.assertFalse(ok.any());self.assertFalse(s.evaluate(base,q,'mahal_gain')[1].any())
        with self.assertRaises(ValueError):fit_support(A,B,Y,g,np.zeros(60,int))
    def fixture(self):
        b,s,f,c,q,_,a,z,y=fixture(43,cal_cluster=3);p=acquire_ood(b,s,f,c,tuple(i%3 for i in range(len(f))),method='shift_supported').proof
        self.assertIsNotNone(p);self.assertTrue(p.gate.active);return b,s,f,c,q,a,z,y,p
    def test_actual_current_cold_unchanged_first_and_budget(self):
        b,s,f,c,q,a,z,y,p=self.fixture();before=b.dumps();v=serve_ood_current(b,p,q,max_second_reads=3);self.assertEqual(v.status,'numeric_forecasts_only');self.assertEqual(v.serving.second_calls,3);self.assertEqual(v,serve_ood_current(KnowledgeBody.loads(before),p,q,max_second_reads=3));self.assertEqual(before,b.dumps())
        first=serve_sequential_current(b,p.base,q,max_second_reads=0);self.assertTrue(all(a==z for a,z in zip(v.serving.rows,first.rows)if not a.second_requested))
        bad=tuple(x if r.second_requested else replace(x,source_b=b'invalid')for x,r in zip(q,v.serving.rows))
        self.assertEqual(v,serve_ood_current(b,p,bad,max_second_reads=3))
    def test_outside_support_before_second_read_and_exact_first(self):
        b,s,f,c,q,a,z,y,p=self.fixture();j=len(f)+len(c);x=np.full(4,.22)
        for k in (0,1):b.write(witness('sourceA',f'sourceA:{j}',f'ent{j}',x,f'witness:{j}:{k}',labels=s[0].labels,source=f'sourceA:{j}:{k}',revision=1),expected_prior=0)
        first=serve_sequential_current(b,p.base,q,max_second_reads=0)
        q=(replace(q[0],source_b=b'invalid'),*q[1:]);v=serve_ood_current(b,p,q,max_second_reads=6);self.assertFalse(v.serving.rows[0].second_requested);self.assertEqual(v.serving.rows[0],first.rows[0])
    def test_actual_source_stale_group_and_forgery(self):
        b,s,f,c,q,a,z,y,p=self.fixture();bad=replace(p,proof_sha='0'*64);self.assertEqual(serve_ood_current(b,bad,q,max_second_reads=6).status,'forged_or_changed_gate')
        bad=replace(p,fit_regions=tuple(0 for _ in p.fit_regions));self.assertEqual(serve_ood_current(b,bad,q,max_second_reads=6).status,'invalid_shift_support')
        b.write(witness('sourceB','sourceB:0','ent0',z[0],'witness:0:0',labels=s[1].labels,source='sourceB:0:0',revision=1),expected_prior=0)
        self.assertEqual(serve_ood_current(b,p,q,max_second_reads=6).status,'stale_support')
    def test_independent_cal_random_stronger_no_B_read(self):
        b,s,f,c,q,_,a,z,y=fixture(41,cal_cluster=3);p=acquire_ood(b,s,f,c,tuple(i%3 for i in range(len(f))),method='nearest_gain').proof
        self.assertFalse(p.gate.active);self.assertLess(p.gate.cal_gain,p.gate.cal_random_gain);v=serve_ood_current(b,p,q,max_second_reads=6)
        self.assertEqual(v.serving.second_calls,0);base=serve_sequential_current(b,p.base,q,max_second_reads=0);self.assertEqual(v.serving.rows,base.rows)
