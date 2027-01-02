"""Honest external cut advance during the last ledger read, detached only.
A read returns its snapshot then external owner advances before verifier returns.
No impossible safety guarantee without serialized producer cut.
"""
from dataclasses import replace
import unittest
from .test_nested_handoff import load
from .test_source_correlation import Fixture as CorrelationFixture
from .test_source_refresh import RefreshFixture
from .test_source_durability import FixtureLedger

class TestFinalCutRace(unittest.TestCase):
    def setUp(self):
        self.core=load()
        if self.core is None:self.skipTest('exact HKB core required')
    def test_external_cut_advances_during_final_ledger_read(self):
        for cls in (CorrelationFixture,RefreshFixture):
            for which in ('reservation','commit'):
                with self.subTest(cls=cls.__name__,ledger=which):
                    x=cls(self.core);calls=0
                    def read(token):
                        nonlocal calls
                        calls+=1
                        # First read supports validation. During final read,
                        # return prior ledger object but honest cut advances.
                        snap=x.r if which=='reservation' else x.c
                        if calls==2:x.cut=(x.world,x.cut[1]+1,x.cut[2])
                        return snap
                    opts={('read_reservation' if which=='reservation' else 'read_commit'):read}
                    with self.assertRaisesRegex(ValueError,'cut|correlation|refresh'):
                        x.verify(x.verifier(**opts))
    def test_external_durable_ledger_advances_during_final_snapshot(self):
        x=FixtureLedger();x.reserve();x.capture();x.commit();x.publish();calls=0
        def read(token):
            nonlocal calls
            calls+=1
            old=x.view(token)
            if calls==2:x.consume() # external fixture owner consumes after snapshot
            return old
        # auth_prefix observes initial current ledger, no native clock change.
        with self.assertRaisesRegex(ValueError,'ledger advanced|changed'):
            x.audit(read_ledger=read)
