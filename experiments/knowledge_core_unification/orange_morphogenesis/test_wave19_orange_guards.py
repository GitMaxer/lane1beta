"""Wave19 regressions for the staged lineage publication boundary."""
import unittest
from unittest.mock import patch
from dataclasses import replace
from .test_projection_basis_archive_v2 import make
from .corpus_context_bank import Packet, ContextBank
from .observed_projection_basis import ObservedProjectionBasis
from .independent_projection_charts import IndependentProjectionCharts
from .projection_chart_repair import prepare_repair
from .projection_repair_lineage import begin, repair, export_lineage

class TestWave19OrangeGuards(unittest.TestCase):
    def test_peer_mutation_after_prepare_not_certified(self):
        keys,ref,p,fit,support,peer,basis=make()
        def bank(b):
            return ContextBank(keys,b.matrix(expected_pin=b.pin()),ref,support,shift=0.)
        neighbor=ObservedProjectionBasis(p,peer,width=8,seed=388,shift=0.)
        nb=bank(neighbor)
        current=IndependentProjectionCharts([('a',basis,bank(basis)),('b',neighbor,nb)])
        line=begin(current,expected_charts=current.pin())
        source=fit[0]
        basis.withdraw(source.source,expected_pin=basis.pin(),expected_source=source.pin)
        replacement=ObservedProjectionBasis(p,fit[1:],width=8,seed=387,shift=0.)
        # Model a legitimate concurrent support transaction after staging and
        # before successor issuance; no private state edit required.
        def racing_prepare(*args,**kwargs):
            result=prepare_repair(*args,**kwargs)
            nb.revoke(support[0].source,expected_pin=nb.pin())
            return result
        with patch(repair.__module__+'.prepare_repair',side_effect=racing_prepare):
            with self.assertRaisesRegex(ValueError,'changed before lineage certification'):
                repair(current,'a',replacement,bank(replacement),expected_current=current.pin(),
                    lineage=line,expected_lineage=line.pin,expected_retained={x.source:x.pin for x in fit[1:]},expected_new={})

    def test_corrupt_nested_tombstone_refused_as_value_error(self):
        keys,ref,p,fit,support,peer,basis=make()
        bank=ContextBank(keys,basis.matrix(expected_pin=basis.pin()),ref,support,shift=0.)
        current=IndependentProjectionCharts([('a',basis,bank)])
        line=begin(current,expected_charts=current.pin())
        bad=replace(line,generation=1,previous=line.pin,retired_sources=([],),retired_content=('a'*64,))
        with self.assertRaisesRegex(ValueError,'retired inventory'):
            export_lineage(bad,expected_lineage=line.pin)

    def test_predictive_policy_deletion_and_noncanonical_receipt_refused(self):
        from .test_evidence_predictive_lease import TestPredictiveLease
        case=TestPredictiveLease();case.setUp();lease=case.lease()
        current=lease.predict('s','r','t',expected_pin=lease.pin())
        with self.assertRaises(AttributeError):
            del lease._sealed
        with self.assertRaises(AttributeError):
            del lease.threshold
        with self.assertRaises(AttributeError):
            lease.threshold=-float('inf')
        self.assertTrue(lease.verify(current,expected_pin=lease.pin()))
        for bad in (replace(current,execution_permitted=0),replace(current,admitted=1),replace(current,sign=True)):
            self.assertFalse(lease.verify(bad,expected_pin=lease.pin()))
