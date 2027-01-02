"""Compact budget parity, independent CAL gate, missing/mismatch and HKB boundary."""
import unittest
from dataclasses import replace
import numpy as np
from .multichart_acquisition import fit_multichart
from .multichart_agreement import compact_agreement,calibrate_gate,score_arrays,SourceObservation,read_agreement
from .multichart_hkb_agreement import compare_hkb_agreement_current
from .multichart_hkb import acquire_multichart_hkb
from .test_multichart_acquisition import fixture
from .test_cross_space import witness


def numeric():
    rng=np.random.default_rng(42);a=rng.normal(size=(60,4));b=a+rng.normal(0,.15,a.shape);y=a+b;g=np.repeat(np.arange(6),10);m,_=fit_multichart(a,b,y,g,2);return a,b,m,compact_agreement(m['single_A'],m['single_B'])

class AgreementTests(unittest.TestCase):
    def test_exact_single_and_equal_fusion_compact_memory(self):
        a,b,m,op=numeric();pa,pb,p=op.pair(a,b)
        np.testing.assert_array_equal(pa,m['single_A'].overlap(a));np.testing.assert_array_equal(pb,m['single_B'].overlap(b));np.testing.assert_allclose(p,m['fusion_equal'].overlap(a,b),atol=2e-14,rtol=0)
        self.assertEqual(op.map_bytes,m['fusion_equal'].map_bytes+8*op.rank);self.assertEqual(op.unknown_rank,2)
        with self.assertRaises(ValueError):compact_agreement(m['single_A'],replace(m['single_B'],target_mean=m['single_B'].target_mean+1))

    def test_cal_gate_group_coverage_and_no_confidence_without_gain(self):
        g=np.repeat(np.arange(3),4);score=np.tile(np.arange(4),3).astype(float);err=score**2
        gate=calibrate_gate(score,err,g,coverage=.5);self.assertTrue(gate.active);self.assertEqual(gate.cal_groups,3);self.assertEqual(gate.threshold,1.)
        bad=calibrate_gate(score,np.ones_like(err),g,coverage=.5);self.assertFalse(bad.active)
        bad=calibrate_gate(np.repeat(np.arange(3),4),err,g,coverage=.5);self.assertFalse(bad.active) # drops one entire actor

    def test_missing_and_identity_mismatch_never_filled(self):
        a,b,m,op=numeric();gate=calibrate_gate(np.tile(np.arange(4),3),np.tile(np.arange(4),3),np.repeat(np.arange(3),4),coverage=.5)
        A=SourceObservation('q',tuple(a[0]));B=SourceObservation('q',tuple(b[0]));bad=SourceObservation('other',tuple(b[0]))
        self.assertEqual(read_agreement(op,gate,A,bad,single_qualified=(True,True)).status,'identity_mismatch')
        q=read_agreement(op,gate,A,None,single_qualified=(True,False));self.assertEqual(q.status,'single_source_candidate');self.assertEqual(q.source_views,(0,));np.testing.assert_array_equal(q.overlap,op.single(a[0],0));self.assertEqual(q.unknown_target_rank,2)
        self.assertEqual(read_agreement(op,gate,None,B,single_qualified=(True,False)).status,'missing_view_unqualified_single')
        self.assertEqual(read_agreement(op,gate,A,B,single_qualified=(True,False)).status,'agreement_unqualified_source_map')
        low=replace(gate,threshold=-1.);q=read_agreement(op,low,A,B,single_qualified=(True,True));self.assertEqual(q.status,'numerical_discrepancy_refused');self.assertFalse(q.overlap)

    def test_actual_hkb_redundant_current_provenance_no_missing_fill(self):
        b,s,f,c,q,setup,a,z,y=fixture(mode='redundant');p=acquire_multichart_hkb(b,s[:2],s[2],f,c,q,20,tolerance=.35,min_coverage=.15);proof={v.name:v.proof for v in p.models}
        self.assertTrue(all(proof[k] is not None for k in ('single_A','single_B','fusion_equal')))
        before=b.dumps();res=compare_hkb_agreement_current(b,proof['single_A'],proof['single_B'],proof['fusion_equal'],q)
        self.assertIn(res.status,('agreement_evaluated','gate_not_calibrated'));self.assertEqual(len(res.rows),len(q));self.assertEqual(b.dumps(),before)
        self.assertTrue(all(r.discrepancy is not None and not r.execution_permitted for r in res.rows))
        # Revise a query source B to absent; no independently qualified typed
        # single-query route here, so refuse instead of inventing source B.
        i=len(f)+len(c);b.write(witness('sourceB',f'sourceB:{i}',f'ent{i}',z[i],f'witness:{i}:0',labels=s[1].labels,source=f'sourceB:{i}:0',revision=1,present=False),expected_prior=0)
        bad=compare_hkb_agreement_current(b,proof['single_A'],proof['single_B'],proof['fusion_equal'],q)
        self.assertEqual(bad.status,'query_source_not_observed');self.assertFalse(bad.rows)

    def test_actual_complementary_joint_not_vetoed_by_invalid_single_pair(self):
        b,s,f,c,q,setup,a,z,y=fixture();p=acquire_multichart_hkb(b,s[:2],s[2],f,c,q,20,tolerance=.35,min_coverage=.15);proof={v.name:v.proof for v in p.models}
        self.assertIsNotNone(proof['joint']);self.assertIsNone(proof['single_A']);self.assertIsNone(proof['single_B'])
        res=compare_hkb_agreement_current(b,proof['single_A'],proof['single_B'],proof['fusion_equal'],q)
        self.assertEqual(res.status,'agreement_unqualified_or_scope_mismatch');self.assertEqual(res.hkb_calls,0)

    def test_hkb_mismatched_query_window_and_scope_policy_refused(self):
        b,s,f,c,q,setup,a,z,y=fixture(mode='redundant',ncal=12,cal_cluster=4);p=acquire_multichart_hkb(b,s[:2],s[2],f,c,q,20,tolerance=.35,min_coverage=.15);proof={v.name:v.proof for v in p.models}
        self.assertTrue(all(proof[k] is not None for k in ('single_A','single_B','fusion_equal')))
        qq=(replace(q[0],source_b=q[1].source_b),replace(q[1],source_b=q[0].source_b),*q[2:])
        res=compare_hkb_agreement_current(b,proof['single_A'],proof['single_B'],proof['fusion_equal'],qq);self.assertEqual(res.status,'query_source_not_observed');self.assertFalse(res.rows)
        res=compare_hkb_agreement_current(b,proof['single_A'],replace(proof['single_B'],tolerance=.5),proof['fusion_equal'],q)
        self.assertEqual(res.status,'agreement_unqualified_or_scope_mismatch');self.assertEqual(res.hkb_calls,0)
