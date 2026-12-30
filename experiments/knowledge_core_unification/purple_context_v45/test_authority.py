import unittest
from types import SimpleNamespace as S
from unittest.mock import Mock
from run import evidence
class TestAuthority(unittest.TestCase):
    def make(self):
        e=S(source_id="x");receipt=object();d=S(authority=True,receipt=S(row=2));p=object()
        q=S(lease=object(),selected=d,source_scope=S(validate_current=lambda c,x:x is p),event=e,receipt=receipt,proposals=[(d,p)])
        w=S(current_event=e,current_receipt=receipt,qualify_fact=Mock(return_value=("QUALIFIED",object())),current_fact=Mock(return_value=True),cues={"x":object()},index=S(read=Mock(return_value=S(status="OBSERVED",row=2))),ro=object(),fact_registry=S(release=Mock()))
        return object(),w,q
    def test_no_row(self):
        c,w,q=self.make();q.selected=None
        self.assertEqual(evidence(c,w,q,"fact_gate"),(20,"NO_CURRENT_ROW"));w.qualify_fact.assert_not_called()
    def test_row_only_without_fact_lookup(self):
        c,w,q=self.make()
        self.assertEqual(evidence(c,w,q,"row_gate"),(4,"CURRENT_ROW"));w.qualify_fact.assert_not_called()
    def test_conflict(self):
        c,w,q=self.make();w.qualify_fact.return_value=("CONFLICT",None)
        self.assertEqual(evidence(c,w,q,"fact_gate"),(20,"CONFLICT"));w.index.read.assert_not_called()
    def test_current_observed(self):
        c,w,q=self.make()
        self.assertEqual(evidence(c,w,q,"fact_gate"),(4,"CURRENT_OBSERVED_QUALIFIED"));w.fact_registry.release.assert_called_once()
    def test_stale_permit_released(self):
        c,w,q=self.make();w.current_fact.return_value=False
        self.assertEqual(evidence(c,w,q,"fact_gate"),(20,"STALE_FACT_PERMIT"));w.fact_registry.release.assert_called_once()
    def test_unobserved_edge_refuses(self):
        c,w,q=self.make();w.index.read.return_value=S(status="UNKNOWN",row=2)
        self.assertEqual(evidence(c,w,q,"fact_gate"),(20,"EDGE_UNKNOWN"));w.fact_registry.release.assert_called_once()
if __name__=="__main__":unittest.main()
