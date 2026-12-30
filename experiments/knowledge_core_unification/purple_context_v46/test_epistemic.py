import unittest
from types import SimpleNamespace as S
from unittest.mock import Mock
from run import evidence_state,cap_for,son_inputs
class TestEpistemic(unittest.TestCase):
    def make(self):
        e=S(source_id='x');receipt=object();d=S(authority=True,receipt=S(row=2));p=object()
        q=S(lease=object(),selected=d,source_scope=S(validate_current=lambda c,x:x is p),event=e,receipt=receipt,proposals=[(d,p)])
        w=S(current_event=e,current_receipt=receipt,qualify_fact=Mock(return_value=('QUALIFIED',object())),current_fact=Mock(return_value=True),cues={'x':object()},index=S(read=Mock(return_value=S(status='OBSERVED',row=2))),ro=object(),fact_registry=S(release=Mock()))
        return object(),w,q
    def test_no_current_row(self):
        c,w,q=self.make();q.selected=None
        self.assertEqual(evidence_state(c,w,q),('NO_CURRENT_ROW','NOT_CHECKED'));w.qualify_fact.assert_not_called()
    def test_conflict_separate_from_unknown(self):
        c,w,q=self.make();w.qualify_fact.return_value=('CONFLICT',None)
        state=evidence_state(c,w,q);self.assertEqual(state,('CONFLICT','NOT_CHECKED'));self.assertEqual(son_inputs(state),(1.,1.));self.assertEqual(son_inputs(('UNKNOWN','NOT_CHECKED')),(1.,0.));w.index.read.assert_not_called()
    def test_observed_fact(self):
        c,w,q=self.make();state=evidence_state(c,w,q);self.assertEqual(state,('QUALIFIED','OBSERVED'));self.assertEqual(cap_for(state,'observed'),4);self.assertEqual(son_inputs(state),(.25,0.));w.fact_registry.release.assert_called_once()
    def test_unlearned_edge(self):
        c,w,q=self.make();w.index.read.return_value=S(status='UNKNOWN',row=2);state=evidence_state(c,w,q)
        self.assertEqual(state,('QUALIFIED','UNKNOWN'));self.assertEqual(cap_for(state,'qualified'),4);self.assertEqual(cap_for(state,'observed'),20);self.assertEqual(son_inputs(state),(.65,0.));w.fact_registry.release.assert_called_once()
    def test_conflict_refuted_row_mismatch_never_accelerate(self):
        for edge in ('CONFLICT','REFUTED','ROW_MISMATCH'):
            self.assertEqual(cap_for(('QUALIFIED',edge),'qualified'),20);self.assertEqual(son_inputs(('QUALIFIED',edge)),(1.,1.))
        c,w,q=self.make();w.index.read.return_value=S(status='OBSERVED',row=3);self.assertEqual(evidence_state(c,w,q),('QUALIFIED','ROW_MISMATCH'));w.fact_registry.release.assert_called_once()
    def test_revocation_after_read(self):
        c,w,q=self.make();w.current_fact.side_effect=[True,False]
        self.assertEqual(evidence_state(c,w,q),('STALE_FACT_PERMIT','NOT_CHECKED'));w.fact_registry.release.assert_called_once()
    def test_release_on_exception(self):
        c,w,q=self.make();w.index.read.side_effect=RuntimeError('test')
        with self.assertRaises(RuntimeError):evidence_state(c,w,q)
        w.fact_registry.release.assert_called_once()
if __name__=='__main__':unittest.main()
