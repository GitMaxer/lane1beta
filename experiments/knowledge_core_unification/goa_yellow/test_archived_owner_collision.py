"""Public N19 reported Event.key collisions are historical metadata only.
No archived Event is reconstructed or admitted. Independent explicit detached
stock fixture owners test the analogous cross-owner and external commit fences.
"""
from dataclasses import replace
import unittest
from .test_nested_handoff import load
from .test_source_correlation import Fixture as CorrelationFixture
from .test_source_refresh import RefreshFixture
from .test_source_association import SourceHarness

# N19 REPORT_RU.md blob 8788c4341143cac718712c3d9c695a5ace6e22cc at
# Orange d43b3964d6c10ec6e2186c8df5608bc10d02c2f1; these 3 rows are public
# historical metadata, not trusted current owner/cut or physical objects.
ARCHIVED_OWNER_COLLISIONS=(
 ('10:0:13f4515e8f9e3e97e0868ba020bd0c17168dce32efc59b3f478d955cafd225d9','N12 13811','N15 14111'),
 ('10:1:13f4515e8f9e3e97e0868ba020bd0c17168dce32efc59b3f478d955cafd225d9','N13 13911','N14 14011'),
 ('10:0:ae0aeac8512e109ebce8029b25c7f2c6377ab70f3faf27b6a16b7d5e6eb18324','N14 14013','N15 14113'),
)

class TestOwnerCollision(unittest.TestCase):
    def setUp(self):
        self.core=load()
        if self.core is None:self.skipTest('exact HKB core required')
    def assert_collision(self,a,b):
        self.assertEqual(a.event.key,b.event.key)
        self.assertEqual(a.event,b.event)
        self.assertIsNot(a.event,b.event)
        self.assertIsNot(a.b.owner,b.b.owner);self.assertIsNot(a.b.bank,b.b.bank);self.assertIsNot(a.b.clock,b.b.clock)
        self.assertEqual(a.b.bank.fingerprint(),b.b.bank.fingerprint())
        self.assertEqual(a.world.version,b.world.version);self.assertIsNot(a.world,b.world)
    def test_public_metadata_not_event_authority(self):
        self.assertEqual(len({k for k,_,_ in ARCHIVED_OWNER_COLLISIONS}),3)
        for key,a,b in ARCHIVED_OWNER_COLLISIONS:
            tick,zone,source=key.split(':')
            self.assertTrue(tick.isdecimal() and zone.isdecimal() and len(source)==64 and a!=b)
        a,b=CorrelationFixture(self.core),CorrelationFixture(self.core);self.assert_collision(a,b)
        # Replacing an original selected receipt with one from an entirely
        # independent detached owner (whose Event.key is *equal*) refuses.
        c=replace(a.c,selected=b.c.selected);a.c=c
        with self.assertRaises(ValueError):a.verify(a.verifier(),event=b.event)
        # Even with callbacks saying yes, foreign selected owner/clock/bank
        # cannot pass. These are fixture controls, NOT physical evidence.
        with self.assertRaisesRegex(ValueError,'selected acquisition authority'):
            a.verify(a.verifier(authenticate_capture=lambda *a:True),event=b.event)
    def test_refresh_equal_key_foreign_owner_and_cut(self):
        a,b=RefreshFixture(self.core),RefreshFixture(self.core);self.assert_collision(a,b)
        # Same Event.key, same bank content and semantic Fact value; exact
        # native owner, bank and incarnation differ, plus exact Map identity.
        a.c=replace(a.c,selected=b.c.selected)
        with self.assertRaisesRegex(ValueError,'selected acquisition authority'):
            a.verify(a.verifier(authenticate_capture=lambda *a:True),event=b.event)
        a,b=RefreshFixture(self.core),RefreshFixture(self.core);self.assert_collision(a,b)
        with self.assertRaisesRegex(ValueError,'foreign or detached refresh'):
            a.verify(a.verifier(),reservation=b.r,commit=b.c,event=b.event)
        a=RefreshFixture(self.core);old=a.cut
        # External commit authentication observes A→B→A with same exact
        # Map pointer/version and same native tick; monotonic cut advances.
        # This is explicit owner ledger simulation, not local fake epoch.
        def commit(c,f,w,l):
            a.cut=(old[0],old[1]+2,old[2])
            return True
        with self.assertRaisesRegex(ValueError,'cut/receipt moved'):
            a.verify(a.verifier(authenticate_commit=commit,authenticate_capture=lambda *args:True))
    def test_nested_adapter_rejects_foreign_owner_even_with_same_event_key(self):
        a,b=SourceHarness(self.core),SourceHarness(self.core)
        self.assertEqual(a.batch.rows[0].acquisition_event.key,b.batch.rows[0].acquisition_event.key)
        self.assertIsNot(a.batch.owner,b.batch.owner);self.assertIsNot(a.batch.clock,b.batch.clock)
        # Complete foreign batch has equal content observations but exact
        # current source/cut objects must match.
        a.batch=b.batch
        with self.assertRaisesRegex(ValueError,'cut/Map/law catalog mismatch'):a.admit(a.adapter(authenticate_acquisition=lambda *a:True))
