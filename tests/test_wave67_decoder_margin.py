"""Pure observer contracts: no synthetic native performance claims."""
import unittest
from ziwago.organism.decoder_margin import margin_rows,compare_margins,associate_drive,compare_drives


def token(pos,prefix,scores,*,event=True,ids=(1,2,9)):
    argmax=ids[max(range(len(ids)),key=lambda i:scores[i])] if event else None
    return {"position":pos,"prefix":prefix,"event":event,"argmax_id":argmax,
            "competition":{"wave67_scores":{"available":event,"ids":list(ids),"scores":scores}},
            "physical":{"frames":[]}}


class MarginTests(unittest.TestCase):
    def test_native_margin_content_and_closure(self):
        r=margin_rows([token(0,[],[.5,.8,.2]),token(1,[1],[.2,.1,.4])],[(1,)],9)
        self.assertAlmostEqual(r[0]["margin"],-.3)
        self.assertEqual((r[0]["target_rank"],r[0]["argmax_expected"]),(2,False))
        self.assertAlmostEqual(r[1]["margin"],.2)
        self.assertEqual(r[1]["kind"],"closure")

    def test_missing_event_off_prefix_and_missing_expected_are_distinct(self):
        r=margin_rows([token(0,[],[.5,.8,.2],event=False),token(1,[2],[.2,.1,.4]),token(0,[],[.3,.4,.5],ids=(3,4,9))],[(1,)],9)
        self.assertEqual([x["reason"] for x in r],["no_native_event","off_reference_prefix","expected_id_absent_from_native_vocab"])

    def test_tie_uses_native_vocab_order(self):
        r=margin_rows([token(0,[],[.5,.5,.1])],[(2,)],9)[0]
        self.assertEqual((r["margin"],r["target_rank"],r["argmax_expected"]),(0.,2,False))

    def test_multi_reference_set_and_matched_prefix_only(self):
        a=margin_rows([token(0,[],[.5,.8,1.]),token(1,[1],[.1,.2,.3])],[(1,),(2,)],9)
        b=margin_rows([token(0,[],[.5,1.2,1.]),token(1,[2],[.1,.2,.3])],[(1,),(2,)],9)
        self.assertEqual(a[0]["target_id"],2)
        def panel(rows):return {"a":{"split":"train","expected_ids":[(1,),(2,)],"wave67_margin":rows}}
        c=compare_margins(panel(a),panel(b))["counts"]
        self.assertEqual((c["common_prefixes"],c["intact_only_prefixes"],c["intervention_only_prefixes"]),(1,1,1))
        self.assertEqual((c["margin_increased"],c["newly_correct_argmax"]),(1,1))

    def test_drive_association_native_frames_missing_and_ambiguity(self):
        t=token(0,[],[.5,.8,.2])
        t["physical"]["frames"]=[{"tick_id":4,"active_zones":[0,1]},{"tick_id":5,"active_zones":[0,1]}]
        rows=[{"tick":4,"column_id":0},{"tick":4,"column_id":1},{"tick":4,"column_id":1},{"tick":5,"column_id":0},{"tick":3,"column_id":0}]
        c=associate_drive([t],rows,[0,1])["counts"]
        self.assertEqual((c["expected_rows"],c["matched_rows"],c["ambiguous_rows"],c["missing_rows"]),(4,2,1,1))
        self.assertEqual(c["unassigned_observed_rows"],3)

    def test_compare_drive_separates_missing_effective_and_actual_drive(self):
        def p(eff,drive):
            r={"tick":4,"column_id":0,"tracked_contacts":3,"input_sha256":"same","gate_sha256":"same",
               "native_ff_drive_sha256":drive,"native_ampa_sha256":drive,"term_sha256":"terms","subset_row_sha256":"subset","by_origin":[],"open_contact_samples":2,
               "nonzero_terms":1,"effective":eff,"term_l1":1.,"native_ff_drive_l1":2.}
            return {"a":{"wave67_drive":{"positions":[{"position":0,"prefix":[],"rows":[r]}]}}}
        c=compare_drives(p({"available":False},"a"),p({"available":True,"sha256":"w"},"b"))["counts"]
        self.assertEqual(c["effective_unavailable"],1);self.assertEqual(c["ff_drive_different"],1)
        self.assertEqual(c["matched_drive_rows"],1)

    def test_invalid_native_argmax_rejected(self):
        t=token(0,[],[.1,.2,.3]);t["argmax_id"]=1
        with self.assertRaises(RuntimeError):margin_rows([t],[(1,)],9)
