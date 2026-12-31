import unittest
from dataclasses import replace
from .test_projection_basis_archive_v2 import make
from .corpus_context_bank import Packet,PackedPacket,ContextBank
from .observed_projection_basis import ObservedProjectionBasis
from .independent_projection_charts import IndependentProjectionCharts
from .projection_repair_lineage import begin,repair,export_lineage,restore_lineage

class TestCumulativeRepairLineage(unittest.TestCase):
    def test_retired_alias_cannot_return_after_a_later_repair(self):
        keys,ref,p,f,s,peer,basis=make();other=ObservedProjectionBasis(p,peer,width=8,seed=388,shift=0.)
        def fit(packets):return ObservedProjectionBasis(p,packets,width=8,seed=387,shift=0.)
        def bank(b):return ContextBank(keys,b.matrix(expected_pin=b.pin()),ref,s,shift=0.)
        initial=IndependentProjectionCharts([('a',basis,bank(basis)),('b',other,bank(other))]);line=begin(initial,expected_charts=initial.pin())
        basis.withdraw(f[0].source,expected_pin=basis.pin(),expected_source=f[0].pin)
        after=fit(f[1:]);owner,one=repair(initial,'a',after,bank(after),expected_current=initial.pin(),lineage=line,expected_lineage=line.pin,expected_retained={x.source:x.pin for x in f[1:]},expected_new={})
        self.assertEqual(one.generation,1);self.assertEqual(one.previous,line.pin)
        archived=export_lineage(one,expected_lineage=one.pin);one=restore_lineage(archived,expected_lineage=one.pin,expected_charts=owner.pin())
        with self.assertRaises(ValueError):restore_lineage(archived,expected_lineage=one.pin,expected_charts=initial.pin())
        after.withdraw(f[1].source,expected_pin=after.pin(),expected_source=f[1].pin)
        alias=PackedPacket.observe('older-retired-renaming',f[0].rows);bad=fit([f[2],alias])
        args=dict(expected_current=owner.pin(),lineage=one,expected_lineage=one.pin,expected_retained={f[2].source:f[2].pin})
        with self.assertRaises(ValueError):repair(owner,'a',bad,bank(bad),**args,expected_new={alias.source:alias.pin})
        with self.assertRaises(ValueError):repair(owner,'a',bad,bank(bad),**(args|{'lineage':replace(one,retired_content=())}),expected_new={alias.source:alias.pin})
        valid=fit([f[2]]);final,two=repair(owner,'a',valid,bank(valid),**args,expected_new={})
        self.assertEqual(two.generation,2);self.assertEqual(two.previous,one.pin);self.assertEqual(set(two.retired_sources),{f[0].source,f[1].source})
        self.assertEqual(len(two.retired_content),2);self.assertEqual(final.pin(),two.charts_pin)
        old=initial.read(keys[1],expected_pin=initial.pin());new=final.read(keys[1],expected_pin=final.pin());self.assertEqual(old.components[1].receipt,new.components[1].receipt)
