import unittest
from dataclasses import replace

from tools.probes.frontier_causal_stability import Admission, Drift, RoleLoss, RolePanel
from tools.probes.frontier_address_admission import AddressLedger, ReleaseEvidence, release


class AddressContracts(unittest.TestCase):
    def setUp(self):
        self.source=AddressLedger.from_source((4,9,2))
        self.ledger=self.source.allocate((4,9,2,7,8))
        credit=RolePanel("B/train",(RoleLoss(0,7,(),2.,True),
                           RoleLoss(1,9,(7,),1.,True)),"physical_training_receipt")
        accepted=Admission("accepted_research_candidate",(),Drift(True,.3,"old",0),.5)
        self.ev=ReleaseEvidence(7,credit,True,True,True,accepted,accepted)

    def test_append_pending_without_rebase(self):
        self.assertEqual(self.ledger.registered,(4,9,2,7,8))
        self.assertEqual(self.ledger.admitted,(4,9,2))
        self.assertEqual(self.ledger.pending,(7,8))
        self.assertEqual(self.source.pending,())

    def test_requested_order_preserved(self):
        self.assertEqual(self.ledger.context_view((8,2,7,4)),(2,4))
        self.assertEqual(self.ledger.context_view((8,7)),())
        self.assertEqual(self.ledger.context_view(()),())

    def test_duplicate_invalid_ids(self):
        for v in [(4,4),(True,9),(-1,4),(4,1.0)]:
            with self.subTest(v=v), self.assertRaises(ValueError):
                AddressLedger.from_source(v)

    def test_no_reorder_remove_or_unregistered(self):
        for v in [(9,4,2,7),(4,9),(4,9,2,7,7)]:
            with self.subTest(v=v), self.assertRaises(ValueError):
                self.source.allocate(v)
        with self.assertRaises(ValueError):
            self.ledger.context_view((11,))

    def test_direct_ledger_rejects_bad_subset(self):
        for admitted in [(2,4),(4,11),(4,4)]:
            with self.subTest(admitted=admitted), self.assertRaises(ValueError):
                AddressLedger((4,9,2),admitted)

    def test_release_requires_all_evidence_and_updates_only_target(self):
        r=release(self.ledger,self.ev)
        self.assertTrue(r.authorized)
        self.assertEqual(r.ledger.admitted,(4,9,2,7))
        self.assertEqual(r.ledger.pending,(8,))
        self.assertEqual(self.ledger.pending,(7,8))

    def test_eventless_stop_refuses_release(self):
        p=replace(self.ev.physical,roles=(self.ev.physical.roles[0],RoleLoss(1,9,(7,),None,False)))
        r=release(self.ledger,replace(self.ev,physical=p))
        self.assertFalse(r.authorized)
        self.assertIn("physical_role_credit_unavailable_or_mismatched",r.reasons)
        self.assertEqual(r.ledger,self.ledger)

    def test_wrong_role_prefix_refuses(self):
        p=replace(self.ev.physical,roles=(self.ev.physical.roles[0],RoleLoss(1,9,(8,),1.,True)))
        self.assertFalse(release(self.ledger,replace(self.ev,physical=p)).authorized)

    def test_wrong_scope_refuses(self):
        p=replace(self.ev.physical,read_scope="teacher")
        self.assertFalse(release(self.ledger,replace(self.ev,physical=p)).authorized)

    def test_no_target_write_fails(self):
        r=release(self.ledger,replace(self.ev,actual_writer_changed=False))
        self.assertIn("native_target_write_unverified",r.reasons)

    def test_no_mesh_or_owner_fails(self):
        r=release(self.ledger,replace(self.ev,full_mesh_verified=False,same_owner_read=False))
        self.assertIn("full_mesh_unverified",r.reasons)
        self.assertIn("same_owner_unverified",r.reasons)

    def test_failed_whole_wave_refuses(self):
        a=replace(self.ev.admission,status="rejected",reasons=("old_budget",),old=Drift(True,3.,"old",1))
        self.assertIn("whole_wave_admission_failed",release(self.ledger,replace(self.ev,admission=a)).reasons)

    def test_forged_nonfinite_gain_or_ratio_refuses(self):
        for a in [replace(self.ev.admission,new_gain=float("nan")),
                  replace(self.ev.admission,new_gain=0.),
                  replace(self.ev.admission,old=Drift(True,1.1,"old",1))]:
            self.assertFalse(release(self.ledger,replace(self.ev,admission=a)).authorized)

    def test_released_endpoint_cannot_hide_quarantined_violation(self):
        a=replace(self.ev.admission,status="rejected",reasons=("old_budget",),old=Drift(True,3.,"old",1))
        self.assertIn("quarantined_endpoint_admission_failed",
                      release(self.ledger,replace(self.ev,quarantined_admission=a)).reasons)

    def test_only_pending_token_can_release(self):
        self.assertIn("address_not_pending",release(self.ledger,replace(self.ev,token=4)).reasons)


if __name__=="__main__":
    unittest.main()
