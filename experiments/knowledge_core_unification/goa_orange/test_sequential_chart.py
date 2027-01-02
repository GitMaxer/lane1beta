import unittest
from dataclasses import replace
import numpy as np
from ..hkb.body import KnowledgeBody,_receipt
from .sequential_chart_hkb import acquire_sequential,serve_sequential_current
from .test_cross_space import witness
from .test_multichart_acquisition import fixture

class SequentialTests(unittest.TestCase):
    def setup_fixture(self):
        b,s,f,c,q,_,a,z,y=fixture(41,cal_cluster=3);p=acquire_sequential(b,s,f,c).proof
        self.assertTrue(p.gate.active);self.assertTrue(p.first_qualified);return b,s,f,c,q,a,z,y,p
    def test_conditional_current_cold_and_unread_source_revision(self):
        b,s,f,c,q,a,z,y,p=self.setup_fixture();before=b.dumps();v=serve_sequential_current(b,p,q)
        self.assertEqual(v.status,'numeric_forecasts_only');self.assertEqual(v.support_calls,108);self.assertEqual(v.first_calls,12);self.assertEqual(v.second_calls,7);self.assertEqual(v,serve_sequential_current(KnowledgeBody.loads(before),p,q));self.assertEqual(before,b.dumps())
        self.assertTrue(all(row.status=='numeric_forecast_only' for row in v.rows))
        i=next(i for i,row in enumerate(v.rows)if not row.second_requested);j=len(f)+len(c)+i
        self.assertEqual(len(v.rows[i].source_roles),1)
        b.write(witness('sourceB',f'sourceB:{j}',f'ent{j}',z[j],f'witness:{j}:0',labels=s[1].labels,source=f'sourceB:{j}:0',revision=1),expected_prior=0)
        self.assertEqual(v.rows,serve_sequential_current(b,p,q).rows)
        # Second read's own actual source revision changes that one receipt,
        # without modifying other outputs and despite equal numeric value.
        i=next(i for i,row in enumerate(v.rows)if row.second_requested);j=len(f)+len(c)+i
        b.write(witness('sourceB',f'sourceB:{j}',f'ent{j}',z[j],f'witness:{j}:0',labels=s[1].labels,source=f'sourceB:{j}:0',revision=1),expected_prior=0)
        w=serve_sequential_current(b,p,q);self.assertNotEqual(v.rows[i].decision_sha,w.rows[i].decision_sha);self.assertEqual(v.rows[i].prediction,w.rows[i].prediction);self.assertEqual(v.rows[:i]+v.rows[i+1:],w.rows[:i]+w.rows[i+1:])
    def test_missing_selected_refuses_only_row_and_no_retry(self):
        b,s,f,c,q,a,z,y,p=self.setup_fixture();v=serve_sequential_current(b,p,q);i=next(i for i,r in enumerate(v.rows)if r.second_requested);j=len(f)+len(c)+i
        for k in (0,1):b.revoke(_receipt(b._active[f'sourceB:{j}:{k}'][0]))
        w=serve_sequential_current(b,p,q);self.assertEqual(w.second_calls,v.second_calls);self.assertEqual(w.rows[i].status,'selected_second_not_observed_or_independent');self.assertEqual(w.rows[:i]+w.rows[i+1:],v.rows[:i]+v.rows[i+1:])
    def test_unselected_packet_not_parsed_and_selected_wrong_role_refusal(self):
        b,s,f,c,q,a,z,y,p=self.setup_fixture();v=serve_sequential_current(b,p,q);i=next(i for i,r in enumerate(v.rows)if not r.second_requested);j=next(i for i,r in enumerate(v.rows)if r.second_requested)
        bad=list(q);bad[i]=replace(q[i],source_b=b'invalid');bad[j]=replace(q[j],source_b=b'invalid');w=serve_sequential_current(b,p,tuple(bad));self.assertEqual(w.rows[i],v.rows[i]);self.assertEqual(w.rows[j].status,'invalid_selected_second');self.assertEqual(w.second_calls,v.second_calls-1)
    def test_cal_refusal_zero_second_reads_and_source_stale(self):
        b,s,f,c,q,_,a,z,y=fixture(41);p=acquire_sequential(b,s,f,c).proof;self.assertFalse(p.gate.active);v=serve_sequential_current(b,p,q);self.assertEqual(v.second_calls,0)
        self.assertEqual(serve_sequential_current(b,replace(p,model_sha='0'*64),q).status,'forged_or_changed_model')
        b.write(witness('sourceB','sourceB:0','ent0',z[0],'witness:0:0',labels=s[1].labels,source='sourceB:0:0',revision=1),expected_prior=0)
        self.assertEqual(serve_sequential_current(b,p,q).status,'stale_support')
    def test_hard_cap_before_second_packet_parse(self):
        b,s,f,c,q,a,z,y,p=self.setup_fixture();v=serve_sequential_current(b,p,q,max_second_reads=2);self.assertEqual(v.second_calls,2)
        keys={i for i,r in enumerate(v.rows)if r.second_requested};bad=tuple(x if i in keys else replace(x,source_b=b'invalid')for i,x in enumerate(q))
        self.assertEqual(v,serve_sequential_current(b,p,bad,max_second_reads=2))
        w=serve_sequential_current(b,p,bad,max_second_reads=0);self.assertEqual(w.second_calls,0)
        self.assertEqual(serve_sequential_current(b,p,q,max_second_reads=-1).status,'invalid_second_read_cap')
    def test_group_dependency_and_foreign_namespace_refused(self):
        b,s,f,c,q,_,a,z,y=fixture(41,shared=True,cal_cluster=3)
        p=acquire_sequential(b,s,f,c);self.assertEqual(p.status,'invalid_or_unqualified_support');self.assertEqual(p.support_calls,108)
        b,s,f,c,q,a,z,y,p=self.setup_fixture();other,*_=fixture(43,cal_cluster=3)
        self.assertEqual(serve_sequential_current(other,p,q).support_calls,0)
        self.assertEqual(serve_sequential_current(other,p,q).status,'invalid_owner_proof')
