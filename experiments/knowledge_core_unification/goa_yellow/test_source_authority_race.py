"""Reproduce detached source authority callback races; no real acquisition
or source writes. Simulated external owner mutates fixture clocks/revision.
"""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from .test_nested_handoff import load
from .test_source_correlation import Fixture as CorrelationFixture
from .test_source_refresh import RefreshFixture
from .test_source_durability import FixtureLedger
from .selected_acquisition_lane import verify_selected_acquisition

class TestSourceAuthorityRace(unittest.TestCase):
    def setUp(self):
        self.core=load()
        if self.core is None:self.skipTest('exact HKB core required')
    def test_selected_callback_native_incarnation_revision_race(self):
        for kind in ('chemistry','cortex','revision','capacity','tick'):
            with self.subTest(kind=kind):
                x=CorrelationFixture(self.core);b=x.b;r=x.c.selected
                def auth(*args):
                    if kind=='chemistry':b.owner.chemistry=SimpleNamespace(tick=b.tick)
                    elif kind=='cortex':b.owner.moe_cortex=SimpleNamespace(global_clock_tick=b.tick)
                    elif kind=='revision':b.bank.revision+=1
                    elif kind=='capacity':b.bank.capacity+=1
                    else:b.owner.chemistry.tick+=1
                    return True
                with self.assertRaises(ValueError):
                    verify_selected_acquisition(receipt=r,owner=b.owner,bank=b.bank,page=x.page,event=x.event,authority=b.authority,clock=b.clock,
                        current_epoch=b.epoch,current_tick=b.tick,authenticate_capture=auth,allow_fixture=True)
    def test_correlation_and_refresh_commit_callback_native_race(self):
        for cls in (CorrelationFixture,RefreshFixture):
            for kind in ('chemistry','cortex','revision','capacity','tick'):
                with self.subTest(cls=cls.__name__,kind=kind):
                    x=cls(self.core);b=x.b
                    def auth(*args):
                        if kind=='chemistry':b.owner.chemistry=SimpleNamespace(tick=b.tick)
                        elif kind=='cortex':b.owner.moe_cortex=SimpleNamespace(global_clock_tick=b.tick)
                        elif kind=='revision':b.bank.revision+=1
                        elif kind=='capacity':b.bank.capacity+=1
                        else:b.owner.chemistry.tick+=1
                        return True
                    with self.assertRaises(ValueError):x.verify(x.verifier(authenticate_commit=auth))
    def test_durable_publish_callback_native_incarnation_race(self):
        for kind in ('chemistry','cortex'):
            with self.subTest(kind=kind):
                x=FixtureLedger();x.reserve();x.capture();x.commit();x.publish()
                def auth(*args):
                    if kind=='chemistry':x.owner.chemistry=SimpleNamespace(tick=7)
                    else:x.owner.moe_cortex=SimpleNamespace(global_clock_tick=7)
                    return True
                with self.assertRaises(ValueError):x.audit(authenticate_current=auth)
