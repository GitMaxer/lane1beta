import unittest, copy
from dataclasses import replace
from unittest.mock import Mock
from audit import *
class Gate(unittest.TestCase):
    def setUp(self):
        self.b=Boundary(1,True,True,False,True,0,1)
        self.a=Authority('CURRENT','CURRENT','QUALIFIED','OBSERVED',True)
    def test_exact_valid_boundary(self):
        self.assertEqual(admission(self.b,self.a),'ADMIT_ONE_EXISTING_RETRY')
    def test_already_eventful_and_no_open_stream(self):
        for b in (replace(self.b,current_event=True),replace(self.b,stream_open=False),
                  replace(self.b,prior_native_event=False),replace(self.b,observed_prefix_len=0)):
            cb=Mock(return_value=self.a)
            self.assertNotEqual(request_retry(b,cb),'ADMIT_ONE_EXISTING_RETRY')
            cb.assert_not_called()
    def test_cap_exhaustion_and_invalid_ledger(self):
        for b in (replace(self.b,used_windows=1),replace(self.b,used_windows=2),replace(self.b,cap=True),replace(self.b,used_windows=-1)):
            self.assertNotEqual(admission(b,self.a),'ADMIT_ONE_EXISTING_RETRY')
    def test_missing_ordinary_window(self):
        self.assertEqual(admission(replace(self.b,ordinary_window_seen=False),self.a),'NO_ORDINARY_WINDOW')
    def test_authority_refusal(self):
        for a in (replace(self.a,row='UNKNOWN'),replace(self.a,lease='UNASSESSED'),replace(self.a,lease='REVOKED'),
                  replace(self.a,fact='UNKNOWN'),replace(self.a,fact='CONFLICT'),replace(self.a,edge='UNKNOWN'),
                  replace(self.a,edge='UNASSESSED'),replace(self.a,same_source=False)):
            self.assertNotEqual(admission(self.b,a),'ADMIT_ONE_EXISTING_RETRY')
    def test_row_only_not_lease_fact_edge(self):
        a=Authority('CURRENT','UNASSESSED','UNASSESSED','UNASSESSED',True)
        self.assertEqual(row_oracle_projection(self.b,a),'ROW_ONLY_OPPORTUNITY')
        self.assertEqual(admission(self.b,a),'LEASE_UNASSESSED')
    def test_revalidate_live_each_boundary(self):
        cb=Mock(side_effect=[self.a,replace(self.a,lease='REVOKED')])
        self.assertEqual(request_retry(self.b,cb),'ADMIT_ONE_EXISTING_RETRY')
        self.assertEqual(request_retry(self.b,cb),'LEASE_REVOKED')
        self.assertEqual(cb.call_count,2)
    def test_unknown_mask_phase_or_boolean_refuses(self):
        cb=Mock(return_value=self.a)
        self.assertEqual(native_retry_admission(self.b,None,True,cb),'NO_OBSERVED_NATIVE_MASK')
        self.assertEqual(native_retry_admission(self.b,True,None,cb),'OWNER_NOT_AWAKE_OR_UNASSESSED')
        self.assertEqual(request_retry(replace(self.b,current_event=None),cb),'INVALID_LEDGER')
        cb.assert_not_called()
        self.assertEqual(native_retry_admission(self.b,True,True,cb),'ADMIT_ONE_EXISTING_RETRY')
    def test_gate_interface_has_no_token_or_label(self):
        self.assertEqual(set(Boundary.__dataclass_fields__),{'observed_prefix_len','prior_native_event','stream_open','current_event','ordinary_window_seen','used_windows','cap'})
        self.assertEqual(set(Authority.__dataclass_fields__),{'row','lease','fact','edge','same_source'})
if __name__=='__main__':unittest.main()
