"""Read-only retrospective controls against pinned genuine archive receipts.

Mutations are in-memory adversarial schema tests, not alternative events or
reconstructed physical replays. No native run or raw artifact publication.
"""
from copy import deepcopy
import json
import os
from pathlib import Path
import unittest

from .archive_receipt_audit import (SMOKE, SMOKE_SHA, ROLE_AGG, ROLE_AGG_SHA,
                                    _load, audit_checkout, audit_nkb1_window)
from .stock_role_transport import audit_stock_window


ROOT=Path(os.environ.get("GOA_ARCHIVE_ROOT",Path(__file__).resolve().parents[3]))


class ArchiveReceipt(unittest.TestCase):
    def smoke_window(self):
        data=_load(ROOT,SMOKE,SMOKE_SHA)
        return data['windows'][0]

    def test_pinned_genuine_window_partial_chronology_and_cap_only(self):
        x=audit_checkout(ROOT);n=x['nkb1_raw_smoke'];w=n['window']
        self.assertEqual((n['reported_total_run_ticks'],n['reported_training_updates']),(28,2))
        self.assertEqual((w['contiguous_frames'],w['unique_active_deliveries'],w['positive_doses']), (4,8,8))
        self.assertEqual((w['reported_page_rows'],w['explicit_source_fallback_rows']),(4,4))
        self.assertEqual((w['afferent_changed_positive_rows'],w['dose_upper_checks'],w['dose_at_upper_bound']),(8,8,8))
        self.assertLessEqual(w['max_upper_residual'],1e-12)
        self.assertIsNone(w['exact_role_schedule_rows'])
        self.assertIsNone(w['exact_dose_rows'])
        self.assertIsNone(w['authenticated_local_event_rows'])
        self.assertFalse(x['strict_live_role_audit_exercised'] or x['current_authority'] or x['execution_permitted'])
        self.assertEqual(x['new_native_ticks'],0)

    def test_public_aggregate_does_not_create_raw_event_rows(self):
        a=audit_checkout(ROOT)['racr_public_aggregate']
        self.assertEqual((a['historical_smoke_ticks'],a['historical_acquired_pages']),(124,4))
        self.assertEqual((a['reported_role_doses'],a['reported_exact_role_doses'],a['reported_page_doses']),(20,20,20))
        self.assertEqual((a['reported_role_mixed_pairs'],a['reported_dose_matched_pairs']),(8,0))
        self.assertFalse(a['independent_row_replay_possible'])
        self.assertIsNone(a['raw_role_windows_in_artifact'])
        for mode in ('observe','CB','role_CB','swap_role','flat_role','gram_role'):
            self.assertEqual(a['source_only_receiver_arms'][mode], {'attempts':8,'complete':4,'decoder_eventful_rows':24})
        self.assertEqual(a['source_only_receiver_arms']['phase_role']['attempts'],0)

    def test_exact_gain_missing_smaller_dose_not_promoted(self):
        window=deepcopy(self.smoke_window())
        # A lower dose is consistent with the cap, not evidence that the gain
        # was known. This mutated row is only a detached adversarial fixture.
        window['deliveries'][0]['dose'] *= .5
        result=audit_nkb1_window(window)
        self.assertEqual(result.dose_upper_checks,8)
        self.assertEqual(result.dose_at_upper_bound,7)
        self.assertGreater(result.max_upper_residual,0)
        self.assertIsNone(result.exact_dose_rows)

    def test_archive_mutation_controls(self):
        good=self.smoke_window()
        mutations=[lambda r:r['frames'][0].update(tick=r['start']+2),
                   lambda r:r['deliveries'][1].update(zone=r['deliveries'][0]['zone']),
                   lambda r:r['deliveries'].reverse(),
                   lambda r:r['frames'][0].update(active=[]),
                   lambda r:r['frames'][0].update(mesh='invalid'),
                   lambda r:r['deliveries'][0].update(afferent=r['deliveries'][0]['base']),
                   lambda r:r['deliveries'][0].update(dose=.5),
                   lambda r:r['deliveries'][0].update(energy=-.1),
                   lambda r:r['deliveries'][0].update(dose=0.),
                   lambda r:r['deliveries'][0].update(record='unbound'),
                   lambda r:r['resonances'][0].update(weight=.1),
                   lambda r:r.update(role_addressed=True),
                   lambda r:r.update(operator_calls=0)]
        for i,mutate in enumerate(mutations):
            with self.subTest(i=i),self.assertRaises(ValueError):
                row=deepcopy(good);mutate(row);audit_nkb1_window(row)

    def test_pin_mismatch_no_readout_authority(self):
        for path in (SMOKE,ROLE_AGG):
            with self.subTest(path=path),self.assertRaisesRegex(ValueError,'checksum mismatch'):
                _load(ROOT,path,'0'*64)

    def test_no_live_role_match_or_local_event_authentication(self):
        window=self.smoke_window()
        # It would be dishonest to manufacture a StockRoleMatch/CoordinateView
        # or Event values from these hashes; actual live audit must refuse.
        self.assertNotIn('role_addressed',window)
        self.assertNotIn('local_events',window)
        self.assertNotIn('gain',window)
        with self.assertRaisesRegex(ValueError,'bounded stock receipt audit'):
            audit_stock_window(None,window,owner=None,bank=None,view=None,lease=None,
                               current_snapshot=None,qualify_owner=None,max_gain=.1)
