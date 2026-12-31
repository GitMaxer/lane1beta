"""M387/388 cold fixture: migration/lineage without fresh sklearn import."""
import base64,unittest
import numpy as np
from .test_cold_projection_archive import FIXTURES,REPAIRED_FIXTURE
from .corpus_context_bank import Packet,PackedPacket,ContextBank,contribution
from .corpus_ppmi_primitives import prior
from .projection_basis_archive_v2 import upgrade_v1,restore,fit_content_pins
from .observed_projection_basis import ProjectionQualifiedContext
from .independent_projection_charts import IndependentProjectionCharts
from .projection_repair_lineage import begin,repair

class TestColdProjectionContent(unittest.TestCase):
    def test_existing_v1_fixture_upgrade_and_repair(self):
        g=np.random.default_rng(42);n=12;keys=g.normal(size=(n,64));ref=[Packet.observe('prior',[list(range(n))])];p=prior(contribution(ref[0],n,3),.75)
        support=[Packet.observe(f'support{i}',[g.integers(0,n,80)])for i in range(3)]
        fitted=[];owners=[];banks=[]
        def cold(fixture,packets):
            encoded,h,owner,prior_pin,pins=fixture
            kw=dict(expected_owner=owner,expected_prior=prior_pin,expected_fit_pins=pins)
            blob,stamp=upgrade_v1(base64.b64decode(encoded),expected_archive=h,original_fit_packets=packets,**kw)
            return restore(blob,expected_archive=stamp,expected_fit_content=fit_content_pins(packets,expected_fit_pins=pins),**kw)
        def bank(b,packets=support):return ContextBank(keys,b.matrix(expected_pin=b.pin()),ref,packets,shift=0.)
        for j,fixture in enumerate(FIXTURES):
            f=[Packet.observe(f'fit{j}-{i}',[g.integers(0,n,60)])for i in range(3)];fitted.append(f);b=cold(fixture,f);owners.append(b);banks.append(bank(b))
        alias=PackedPacket.observe('alias-of-fit',fitted[0][0].rows);bad=bank(owners[0],[alias,*support[1:]])
        with self.assertRaises(ValueError):ProjectionQualifiedContext(owners[0],bad,expected_basis=owners[0].pin(),expected_bank=bad.pin())
        c=IndependentProjectionCharts([('a',owners[0],banks[0]),('b',owners[1],banks[1])]);line=begin(c,expected_charts=c.pin());before=c.read(keys[1],expected_pin=c.pin())
        src=fitted[0][0];owners[0].withdraw(src.source,expected_pin=owners[0].pin(),expected_source=src.pin);new=cold(REPAIRED_FIXTURE,fitted[0][1:])
        out,successor=repair(c,'a',new,bank(new),expected_current=c.pin(),lineage=line,expected_lineage=line.pin,expected_retained={x.source:x.pin for x in fitted[0][1:]},expected_new={});after=out.read(keys[1],expected_pin=out.pin())
        self.assertIsNone(c.read(keys[1],expected_pin=c.pin()).full);self.assertIsNotNone(after.full);self.assertEqual(before.components[1].receipt,after.components[1].receipt);self.assertTrue(np.array_equal(before.components[1].field,after.components[1].field));self.assertEqual(successor.retired_sources,(src.source,))
